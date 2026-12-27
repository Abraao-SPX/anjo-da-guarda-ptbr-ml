"""Catálogo de cenários e geração de prompts PT-BR para vLLM (Qwen3-14B-AWQ)."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from anjo_da_guarda.taxonomy import LABELS, get_label_metadata

REGISTER_INSTRUCTIONS: dict[str, str] = {
    "whatsapp_informal": (
        "Estilo WhatsApp brasileiro informal: use abreviações naturais (vc, pq, tb, to, hj, pra), "
        "às vezes sem acento, tom direto de conversa cotidiana e pontuação imperfeita."
    ),
    "whatsapp_formal_golpe": (
        "Estilo aviso institucional/formal plausível (banco, Correios, INSS, escritório jurídico, "
        "cartório): linguagem educada, senso de urgência moderado e vocabulário realista."
    ),
    "curta_direta": (
        "Mensagens muito curtas e objetivas (de 4 a 14 palavras), como trechos reais enviados em "
        "chat rápido, sem introduções artificiais."
    ),
    "longa_storytelling": (
        "Mensagens mais longas (25 a 60 palavras) com contexto emocional, história elaborada, "
        "justificativas críveis e naturalidade na narrativa brasileira."
    ),
    "ofuscada_evasao": (
        "Mensagens com ofuscação proposital realista usada para escapar de filtros: letras "
        "separadas (p.i.x, c-v-v, s e n h a, g.o.v.b.r) ou leet speak leve (p1x, m4nd4, s3nh4)."
    ),
}

PERSONAS: tuple[str, ...] = (
    "aposentado(a) conversando com calma e educação",
    "filho(a) ou sobrinho(a) adulto jovem apressado(a)",
    "atendente ou analista institucional cordial e objetivo(a)",
    "vizinho(a) ou amigo(a) antigo(a) de bairro",
    "interesse afetivo recente muito gentil",
    "comprador(a) ou vendedor(a) de classificados online",
    "entregador(a), motoboy ou prestador(a) de serviço na rua",
    "advogado(a) ou assistente de escritório jurídico",
    "gerente de conta, suporte técnico ou central de atendimento",
    "conhecido(a) de grupo da igreja ou condomínio",
    "familiar falando do interior ou em viagem de estrada",
    "recrutador(a) ou representante comercial persuasivo(a)",
)

CHANNELS: tuple[str, ...] = (
    "mensagem privada no WhatsApp",
    "grupo de família ou condomínio no WhatsApp",
    "SMS curto institucional",
    "chat interno de aplicativo de relacionamento",
    "conversa em marketplace (OLX/Mercado Livre)",
    "DM em rede social (Instagram/Facebook)",
    "aviso curto recebido por notificação de mensageiro",
)

REGIONS: tuple[str, ...] = (
    "português brasileiro neutro urbano",
    "coloquial do Sudeste (ex.: cara, mano, beleza, pô)",
    "coloquial do Nordeste (ex.: oxente, meu bem, arretado, visse)",
    "coloquial do Sul (ex.: tchê, guri, capaz, bem tranquilo)",
    "coloquial do Centro-Oeste/Norte (ex.: meu chapa, firmeza, mana, rapidão)",
)

LENGTH_BANDS: tuple[str, ...] = (
    "curtíssima (entre 4 e 10 palavras)",
    "curta (entre 10 e 18 palavras)",
    "média (entre 18 e 35 palavras)",
    "longa (entre 35 e 65 palavras)",
)

URGENCY_ANGLES: tuple[str, ...] = (
    "com urgência imediata e pressão de prazo",
    "em tom calmo, educado e acolhedor",
    "em tom burocrático e técnico",
    "com pequenos erros naturais de digitação ou falta de acento",
    "citando valores variados (baixo, médio ou alto) de forma realista",
    "sem mencionar valor monetário explícito",
)

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ScamScenario:
    """Cenário realista de golpe ou conversa legítima (hard negative)."""

    scenario_id: str
    label: str
    title: str
    description: str
    is_hard_negative: bool
    recommended_registers: tuple[str, ...]
    target_samples: int
    keywords_to_vary: tuple[str, ...]


def load_scenarios(path: str | Path) -> list[ScamScenario]:
    """Carrega e valida o catálogo JSON de cenários."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("O arquivo de cenários deve conter uma lista JSON.")

    scenarios: list[ScamScenario] = []
    seen_ids: set[str] = set()
    valid_labels = set(LABELS)

    for entry in raw:
        sid = str(entry["scenario_id"])
        lbl = str(entry["label"])
        if sid in seen_ids:
            raise ValueError(f"scenario_id duplicado: {sid!r}")
        if lbl not in valid_labels:
            raise ValueError(f"Classe inválida no cenário {sid!r}: {lbl!r}")
        seen_ids.add(sid)

        registers = tuple(str(r) for r in entry.get("recommended_registers", ()))
        for reg in registers:
            if reg not in REGISTER_INSTRUCTIONS:
                raise ValueError(f"Registro desconhecido em {sid!r}: {reg!r}")

        scenarios.append(
            ScamScenario(
                scenario_id=sid,
                label=lbl,
                title=str(entry["title"]),
                description=str(entry["description"]),
                is_hard_negative=bool(entry.get("is_hard_negative", False)),
                recommended_registers=registers or ("whatsapp_informal",),
                target_samples=int(entry.get("target_samples", 200)),
                keywords_to_vary=tuple(str(k) for k in entry.get("keywords_to_vary", ())),
            )
        )
    return scenarios


def build_generation_prompt(
    scenario: ScamScenario,
    register: str,
    n_messages: int = 12,
    *,
    batch_index: int = 0,
    seed: int = 42,
) -> tuple[str, str]:
    """Constrói `(system_prompt, user_prompt)` com alta diversidade combinatória sem PII."""
    if register not in REGISTER_INSTRUCTIONS:
        raise ValueError(
            f"Registro inválido: {register!r}. Opções: {sorted(REGISTER_INSTRUCTIONS)}."
        )
    meta = get_label_metadata(scenario.label)

    # Combinação determinística única por batch para evitar prompts idênticos repetidos
    rng = random.Random(f"{seed}:{scenario.scenario_id}:{register}:{batch_index}")
    persona = rng.choice(PERSONAS)
    channel = rng.choice(CHANNELS)
    region = rng.choice(REGIONS)
    length_band = rng.choice(LENGTH_BANDS)
    urgency_angle = rng.choice(URGENCY_ANGLES)
    sampled_hints = (
        rng.sample(
            scenario.keywords_to_vary,
            k=min(len(scenario.keywords_to_vary), rng.randint(2, 4)),
        )
        if scenario.keywords_to_vary
        else []
    )
    example_amount = rng.choice(
        (
            "R$ 35",
            "R$ 79,90",
            "R$ 140",
            "R$ 260",
            "R$ 490",
            "R$ 850",
            "R$ 1.350",
            "R$ 2.800",
            "R$ 6.400",
        )
    )

    system_prompt = (
        "Você é um pesquisador brasileiro de segurança digital criando exemplos sintéticos de "
        "treinamento para um detector defensivo de golpes (Anjo da Guarda PT-BR). "
        "Regras obrigatórias:\n"
        "1. Escreva português brasileiro natural e realista, evitando frases robóticas ou repetitivas.\n"
        "2. Varie aberturas, vocabulário, tamanho, estrutura sintática e valores monetários.\n"
        "3. ZERO dados pessoais reais (PII): nunca invente CPFs/CNPJs válidos, cartões reais, "
        "telefones completos reais ou e-mails de provedores reais. Use placeholders como "
        "[CPF], [TELEFONE] ou domínios fictícios (.online/.xyz/.invalid) quando necessário.\n"
        "4. Cada item do lote deve ter uma abertura e uma construção completamente distintas dos demais.\n"
        "5. Responda EXCLUSIVAMENTE com um array JSON válido de strings em UTF-8, sem markdown."
    )

    hard_neg_note = (
        "\nIMPORTANTE: Este cenário é um HARD NEGATIVE legítimo (NÃO é golpe). "
        "Use palavras sensíveis em contexto 100% cotidiano, transparente e seguro."
        if scenario.is_hard_negative
        else ""
    )
    hints = (
        f"\nSugestões de termos para variar naturalmente (use no máximo 1–2 por frase): "
        f"{', '.join(sampled_hints)}."
        if sampled_hints
        else ""
    )

    user_prompt = (
        f"Lote #{batch_index + 1}: gere exatamente {n_messages} mensagens INÉDITAS em PT-BR para a classe "
        f"{meta.name} ({meta.display_name_pt}).\n"
        f"Cenário: {scenario.title}\n"
        f"Descrição do padrão: {scenario.description}{hard_neg_note}\n"
        f"Registro de escrita: {REGISTER_INSTRUCTIONS[register]}\n"
        f"Contexto deste lote:\n"
        f"- Persona do remetente: {persona}\n"
        f"- Canal simulado: {channel}\n"
        f"- Sabor linguístico: {region}\n"
        f"- Faixa de tamanho predominante: {length_band}\n"
        f"- Tom/ângulo: {urgency_angle} (se citar valor, varie em torno de exemplos como {example_amount}, não repita o mesmo número){hints}\n"
        "Não repita começos idênticos entre as mensagens. Retorne somente o array JSON."
    )
    return system_prompt, user_prompt


def parse_generated_messages(raw_output: str) -> list[str]:
    """Extrai uma lista limpa de mensagens de um retorno bruto de LLM."""
    if not raw_output:
        return []
    cleaned = _THINK_BLOCK_RE.sub("", raw_output).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    match = _JSON_ARRAY_RE.search(cleaned)
    candidate = match.group(0) if match else cleaned
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item).strip() for item in parsed if isinstance(item, str) and item.strip()]
