"""Pré-processamento seguro (sem corromper números) e extração de sinais de ofuscação."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

ZERO_WIDTH_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u2060")
_ZERO_WIDTH_RE = re.compile("[" + "".join(ZERO_WIDTH_CHARS) + "]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_WS_RE = re.compile(r"\s+")

# Detecta sequências de 3+ letras únicas separadas por espaço, ponto, hífen ou barra (ex.: p.i.x, c-v-v)
_SPACED_LETTERS_RE = re.compile(r"(?<!\w)(?:[a-zA-ZÀ-ÿ][.\-_/ ]+){2,}[a-zA-ZÀ-ÿ](?!\w)")
_URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|(?:bit\.ly|tinyurl\.com|t\.me|t\.co|cutt\.ly)/\S+"
    r"|\b[a-z0-9][a-z0-9\-]{2,}\.(?:xyz|online|top|site|click|shop|vip|club|app|info|live|link)\b"
    r"|\b\w+\.(?:apk|exe|bat|scr)\b)",
    re.IGNORECASE,
)
_MIGRATION_RE = re.compile(
    r"\b(?:whatsapp|zap|wpp|telegram|sair\s+desse\s+app|sair\s+do\s+aplicativo|fora\s+do\s+app)\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"\S+")

# Mapa conservador aplicado apenas a tokens alfanuméricos mistos (nunca em números puros!)
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a"})


@dataclass(frozen=True)
class TextSignals:
    """Sinais auxiliares extraídos do texto bruto sem destruir o conteúdo original."""

    has_zero_width: bool = False
    has_spaced_obfuscation: bool = False
    has_leet_obfuscation: bool = False
    has_url: bool = False
    has_phone_or_whatsapp_migration: bool = False

    def to_dict(self) -> dict[str, bool]:
        """Serializa os sinais para JSON."""
        return asdict(self)

    def active_labels_pt(self) -> list[str]:
        """Retorna descrições legíveis dos sinais ativos em português."""
        labels: list[str] = []
        if self.has_zero_width:
            labels.append("Caracteres invisíveis (zero-width)")
        if self.has_spaced_obfuscation:
            labels.append("Texto ofuscado com separadores (ex.: p.i.x / c-v-v)")
        if self.has_leet_obfuscation:
            labels.append("Substituição de letras por números/símbolos (leet speak)")
        if self.has_url:
            labels.append("Link, domínio suspeito ou arquivo executável")
        if self.has_phone_or_whatsapp_migration:
            labels.append("Menção a mensageiro externo (WhatsApp/Telegram)")
        return labels


def _is_leet_token(token: str) -> bool:
    """Identifica se um token mistura letras e dígitos típicos de leet speak.

    Ignora números puros (ex.: '1500', '5%'), ordinais ('14º'), valores monetários ('R$1500'),
    prazos ('24h', '30d') e URLs/e-mails.
    """
    stripped = token.strip(".,;:!?()[]\"'")
    if not stripped or "http" in stripped.lower() or "www." in stripped.lower():
        return False
    # Ignora e-mails reais para não confundir parte local com leet speak
    if "@" in stripped and "." in stripped.split("@")[-1]:
        return False
    # Ignora padrões de duração/unidade comuns (ex.: 24h, 48hs, 10x, 5g, 14o, 30dias)
    if re.fullmatch(
        r"\d+(?:[.,]\d+)?(?:h|hs|min|d|dias|x|k|gb|mb|g|kg|º|ª|o|a|%|r\$)", stripped, re.I
    ):
        return False
    if re.fullmatch(r"[rR]\$?\d+(?:[.,]\d+)*", stripped):
        return False
    # Ignora códigos de modelo/siglas curtas com dígitos ao final (ex.: v2, 3g, br101)
    if re.fullmatch(r"[a-zA-Z]{1,2}\d{1,3}", stripped):
        return False

    has_alpha = any(ch.isalpha() for ch in stripped)
    has_leet_char = any(ch in "01345@" for ch in stripped)
    if not (has_alpha and has_leet_char):
        return False

    # Exige ao menos 3 caracteres e mistura interna de letra + dígito/símbolo leet
    if len(stripped) < 3:
        return False
    # Evita marcar sufixos numéricos simples como "anos2" ou "pix2025" sem troca de letra
    if re.fullmatch(r"[a-zA-ZÀ-ÿ]+[0-9]+", stripped):
        return False
    return True


def _collapse_spaced_match(match: re.Match[str]) -> str:
    """Colapsa sequências como 'p.i.x' ou 'd i n h e i r o' em uma única palavra."""
    raw = match.group(0)
    # Remove apenas se a parte alfabética tiver pelo menos 3 letras
    letters_only = re.sub(r"[.\-_/ ]+", "", raw)
    # Evita colapsar frases curtas naturais como 'a b c' com apenas espaços se forem artigos isolados
    if len(letters_only) < 3:
        return raw
    return letters_only


def normalize_text(text: str) -> str:
    """Normaliza o texto preservando capitalização, acentos, ordinais (14º) e pontuação de ofuscação.

    Ideal para alimentar Transformers cased (ex.: BERTimbau-base e mDeBERTa-v3).
    """
    if not text:
        return ""
    # Usa NFC (e não NFKC) para preservar ordinais portugueses como '14º' e '1ª'
    normalized = unicodedata.normalize("NFC", str(text))
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = _CONTROL_CHARS_RE.sub(" ", normalized)
    normalized = _MULTI_WS_RE.sub(" ", normalized).strip()
    return normalized


def extract_signals(raw_text: str) -> TextSignals:
    """Extrai sinais estruturais e de evasão a partir do texto original."""
    if not raw_text:
        return TextSignals()
    raw = str(raw_text)
    has_zero_width = bool(_ZERO_WIDTH_RE.search(raw))
    cleaned = normalize_text(raw)

    spaced_found = False
    for match in _SPACED_LETTERS_RE.finditer(cleaned):
        candidate = match.group(0)
        tokens = re.split(r"[.\-_/ ]+", candidate)
        # Garante que há ao menos 3 tokens de 1 caractere
        if len([t for t in tokens if len(t) == 1]) >= 3:
            spaced_found = True
            break

    has_leet = any(_is_leet_token(tok) for tok in _TOKEN_RE.findall(cleaned))
    has_url = bool(_URL_RE.search(cleaned))
    has_migration = bool(_MIGRATION_RE.search(cleaned))

    return TextSignals(
        has_zero_width=has_zero_width,
        has_spaced_obfuscation=spaced_found,
        has_leet_obfuscation=has_leet,
        has_url=has_url,
        has_phone_or_whatsapp_migration=has_migration,
    )


def deobfuscate_for_heuristics(text: str) -> str:
    """Prepara texto para regras heurísticas sem corromper números puros.

    Diferente do `limpar_texto()` legado do BeyondTime v1 (que transformava '5%' em 's%'
    e '1500' em 'isoo'), esta função aplica leet speak exclusivamente em tokens mistos
    (ex.: 'p1x' -> 'pix', 'm4nd4' -> 'manda') e colapsa letras espaçadas ('p.i.x' -> 'pix').
    """
    cleaned = normalize_text(text).lower()
    if not cleaned:
        return ""

    # Colapsa sequências ofuscadas com ponto, hífen ou espaço (ex.: p.i.x -> pix)
    cleaned = _SPACED_LETTERS_RE.sub(_collapse_spaced_match, cleaned)

    output_tokens: list[str] = []
    for tok in _TOKEN_RE.findall(cleaned):
        if _is_leet_token(tok):
            output_tokens.append(tok.translate(_LEET_MAP))
        else:
            output_tokens.append(tok)
    return " ".join(output_tokens)


def strip_accents(text: str) -> str:
    """Remove diacríticos Unicode preservando caracteres base."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )
