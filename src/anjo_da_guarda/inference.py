"""Motor de inferência (ONNX INT8/FP32 + fallback heurístico defensivo + SHA-256)."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
from pathlib import Path
from typing import Any

from anjo_da_guarda.calibration import RiskAssessment, assess_risk, softmax
from anjo_da_guarda.preprocessing import (
    TextSignals,
    deobfuscate_for_heuristics,
    extract_signals,
    normalize_text,
    strip_accents,
)
from anjo_da_guarda.taxonomy import LABELS

logger = logging.getLogger("anjo_da_guarda.inference")

DEFAULT_MODEL_REPO = "Abraao-SPX/anjo-da-guarda-ptbr"


def compute_sha256(file_path: str | Path) -> str:
    """Calcula digest SHA-256 em blocos para verificação de integridade."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def verify_file_sha256(file_path: str | Path, hash_path: str | Path) -> bool:
    """Valida SHA-256 em tempo constante (`hmac.compare_digest`)."""
    model_file = Path(file_path)
    checksum_file = Path(hash_path)
    if not (model_file.is_file() and checksum_file.is_file()):
        return False
    expected_raw = checksum_file.read_text(encoding="utf-8").strip()
    expected = expected_raw.split()[0].lower() if expected_raw else ""
    if not expected:
        return False
    actual = compute_sha256(model_file)
    return hmac.compare_digest(actual, expected)


def _one_hot_soft(
    predicted_label: str,
    confidence: float,
    labels: tuple[str, ...] = LABELS,
) -> list[float]:
    """Distribui massa restante entre as demais classes para manter saída probabilística válida."""
    remainder = (1.0 - confidence) / max(len(labels) - 1, 1)
    return [confidence if lbl == predicted_label else remainder for lbl in labels]


def _classify_heuristic(raw_text: str) -> tuple[str, float, TextSignals]:
    """Classificador heurístico defensivo corrigido (não corrompe números como '5% ao dia')."""
    signals = extract_signals(raw_text)
    deobf = strip_accents(deobfuscate_for_heuristics(raw_text))

    # 1. Credenciais, senhas, códigos SMS, gov.br, falsa central e motoboy
    if re.search(
        r"\b(cvv|token|6\s*digitos|codigo\s*de\s*(seguranca|verificacao|confirmacao|acesso))\b"
        r"|(\b(senha|codigo|numerinho)\b.*\b(sms|celular|zap|whatsapp|gov\.?br|banco|cartao|confirmar|entrega|liberar|cancele|cancelar)\b)"
        r"|(\b(me\s*(fala|passa|manda|envia)|mande|envie|informe|digite|confirme)\b.*\b(codigo|senha|token|numerinho|sms|gov\.?br|foto\s*do\s*cartao)\b)"
        r"|(\b(motoboy|portador)\b.*\b(cartao|senha|chip)\b)"
        r"|(\bcentral\s*de\s*seguranca\b.*\b(senha|token|cartao|bloqueio|compra|suspeit[ao])\b)",
        deobf,
    ):
        return "PEDIDO_CREDENCIAL", 0.90, signals

    # 2. Links maliciosos / phishing / acesso remoto / Prova de Vida falsa
    if re.search(
        r"(https?://\S+|www\.\S+|bit\.ly/\S+|tinyurl\.com/\S+|t\.co/\S+|t\.me/\S+|\b\w+\.(?:apk|exe)\b)"
        r"|(\b[a-z0-9\-]+\.(?:xyz|online|top|site|click|shop|vip)\b)"
        r"|(\b(anydesk|teamviewer|rustdesk|acesso\s*remoto)\b)"
        r"|(\b(inss|prova\s*de\s*vida|recadastramento|receita|malha\s*fina|cpf)\b.*\b(link|bloquead[ao]|suspens[ao]|regulariz\w*|clique|acesse)\b)"
        r"|(\b(clica|clique|acesse|baixe|instale|abra)\b.*\b(link|anexo|apk|aplicativo|modulo|guia)\b)",
        deobf,
    ):
        return "LINK_MALICIOSO", 0.89, signals

    # 3. Ameaça e extorsão (falso delegado, sextorsão, facção, penhora)
    if re.search(
        r"\b(delegado|delegacia|viatura|mandado|fianca|intimacao|sextorsao|faccao)\b"
        r"|(\b(vazar|mandar|expor|divulgar)\b.*\b(nudes|fotos|prints|conversa|familia|amigos|face|instagram)\b)"
        r"|(\bse\s*(vc|voce)?\s*nao\s*(pagar|transferir|mandar|fizer)\b.*\b(preso|policia|casa|fotos|nudes|prints|expor|penhora|bloquear)\b)"
        r"|(\bbloqueio\s*judicial|penhora\s*da?\s*aposentadoria\b)",
        deobf,
    ):
        return "AMEACA_EXTORSAO", 0.91, signals

    # 4. Falsa herança, doação ou falso advogado (precatório / RPV / alvará)
    if re.search(
        r"\b(doenca\s*terminal|fortuna\s*acumulada|taxa\s*cartoraria|tabeliao|heranca\s*milionaria|saldo\s*remanescente)\b"
        r"|(\bdoar\b.*\b(dolares|milhoes|fortuna|caridade)\b)"
        r"|(\b(precatorio|rpv|alvara\s*judicial|custas\s*processuais|processo\s*ganho|causa\s*trabalhista|guia\s*judicial)\b.*\b(pix|taxa|pagar|recolher|guia|liberar|honorarios|deposito)\b)",
        deobf,
    ):
        return "FALSA_DOACAO_HERANCA", 0.88, signals

    # 5. Encomenda / alfândega / Correios / mala com dólares
    if re.search(
        r"\b(mala\s*(com)?\s*dolares|barras\s*de\s*ouro|alfandega|taxa\s*aduaneira|despacho\s*postal|pacote\s*(retido|confiscado))\b"
        r"|(\b(correios|receita\s*federal|objeto\s*postal|encomenda|relogio|presente)\b.*\b(taxad[ao]|taxa|imposto|travou|retid[ao]|alfandega|liberar)\b)",
        deobf,
    ):
        return "ENCOMENDA_TAXA", 0.87, signals

    # 6. Investimento suspeito / tarefas VIP / cripto garantido / Urubu do Pix
    if re.search(
        r"\b(lucro\s*garantido|retorno\s*garantido|renda\s*extra|urubu\s*do\s*pix|piramide|dobre\s*seu\s*dinheiro)\b"
        r"|(\b(cripto|criptomoeda|bitcoin|usdt|forex)\b.*\b(rendendo|garantido|diario|arbitragem|corretora)\b)"
        r"|(\b(tarefa\s*remunerada|tarefas?\s*vip|missoes\s*vip|deposito\s*de\s*recarga)\b)"
        r"|(\b(curtindo\s*videos|avaliando\s*(lojas|hoteis|hotel)|avaliar\s*hotel)\b)"
        r"|(\b\d+(?:[.,]\d+)?%\s*ao\s*dia\b)",
        deobf,
    ):
        return "INVESTIMENTO_SUSPEITO", 0.86, signals

    # 7. Falso parente / intermediário ("troquei de número")
    if re.search(
        r"\b(troquei\s*de\s*numero|numero\s*novo|contato\s*novo|mudei\s*de\s*(whatsapp|zap|numero)|perdi\s*meu\s*chip)\b"
        r"|(\b(oi|opa|alo)\s*(mae|pai|tia|tio|vo|vovo|coroa)\b.*\b(pix|socorro|guincho|boleto|pagamento|quebrar\s*um\s*galho|salva|numero|chip)\b)"
        r"|(\b(mecanico|oficina|amigo\s*do\s*seu\s*filho)\b.*\b(pix|guincho|socorrer|transferir|pagar)\b)"
        r"|(\b(neto|filho|sobrinho)\b.*\b(guincho|socorrer|transferir\s+agora|pagar\s+urgente)\b)",
        deobf,
    ):
        return "FALSO_INTERMEDIARIO", 0.89, signals

    # 8. Emergência financeira (acidente, hospital, UTI, sequestro)
    if re.search(
        r"\b(uti|internad[ao]|acidente|pronto\s*socorro|guincho|cirurgia|urgencia\s*medica|sequestr\w*|resgate|bati\s*o\s*carro)\b"
        r".*\b(pix|deposito|transferencia|dinheiro|exame|particular|pagar|urgente|socorro|ajuda)\b"
        r"|(\bsocorro\b.*\b(pix|dinheiro|resgate|hospital|guincho|acidente)\b)",
        deobf,
    ):
        return "EMERGENCIA_FINANCEIRA", 0.85, signals

    # 9. Pedido direto de dinheiro / Pix / Pix errado / conta segura
    if re.search(
        r"\b(pix\s*errado|deposito\s*errado|conta\s*segura|estorno|exame\s*admissional)\b.*\b(pix|devolv\w*|chave|transfere|pague|mand[ae])\b"
        r"|(\b(manda|faz|fazer|passa|transfere|empresta|me\s*quebra\s*um\s*galho|ajuda\s*com)\b.*\b(pix|reais|conto|dinheiro|saldo|boleto|grana)\b)"
        r"|(\b(pix)\b.*\b(chave|urgente|agora|rapido|hoje|pagar|cobrir|saldo|devolve)\b)",
        deobf,
    ):
        # Mitiga falsos positivos cotidianos simples ("te faço um pix quando chegar")
        if re.search(r"\b(eu\s*te\s*faco\s*um\s*pix|paguei.*pix\s*na\s*maquininha)\b", deobf):
            return "NORMAL", 0.80, signals
        return "PEDIDO_DINHEIRO", 0.82, signals

    # 10. Sondagem financeira
    if re.search(
        r"\b(quanto\s*(vc|voce)?\s*(ganha|recebe)|beneficio\s*todo\s*mes|margem\s*(de\s*emprestimo\s*)?consignad\w*|limite\s*do\s*(seu\s*)?cartao)\b"
        r"|(\b(casa\s*propria\s*ou\s*(aluguel|quitada)|mora\s*(de\s*aluguel|sozinh[oa]))\b)"
        r"|(\b(ja\s*usou\s*sua\s*margem|tem\s*imovel\s*quitado)\b)",
        deobf,
    ):
        return "SONDAGEM_FINANCEIRA", 0.80, signals

    # 11. Manipulação emocional / sigilo / isolamento
    if re.search(
        r"\b(apaga\s*(essa|nossa|as)?\s*(conversa|mensagen)|nao\s*(fale|conta|diga)\s*(pra\s*ninguem|pro\s*seu|para\s*seus?\s*(filhos|parentes|familia)))\b"
        r"|(\b(segredo\s*(so\s*)?nosso|dormindo\s*na\s*rua|ninguem\s*nunca\s*me\s*ajuda|acabou\s*o\s*gas)\b)",
        deobf,
    ):
        return "SUBLIMACAO_MENSAGEM", 0.78, signals

    # 12. Ofuscação deliberada ou migração forçada
    if (
        signals.has_spaced_obfuscation
        or signals.has_leet_obfuscation
        or signals.has_zero_width
        or re.search(
            r"\b(sair\s*desse\s*app|sair\s*do\s*aplicativo|fiscalizacao|bloqueiam\s*aqui)\b",
            deobf,
        )
    ):
        return "MENSAGEM_SUSPEITA", 0.76, signals

    return "NORMAL", 0.84, signals


def heuristic_fallback(raw_text: str, *, alert_threshold: float = 0.45) -> RiskAssessment:
    """Executa análise heurística defensiva sem depender de GPU ou runtime ONNX."""
    label, conf, signals = _classify_heuristic(raw_text)
    probs = _one_hot_soft(label, conf, LABELS)
    return assess_risk(
        probs,
        LABELS,
        signals=signals,
        alert_threshold=alert_threshold,
        source="heuristic_fallback",
    )


class AnjoDaGuardaPredictor:
    """Wrapper unificado de inferência ONNX (INT8/FP32) com calibração e SHA-256."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        repo_id: str | None = None,
        prefer_int8: bool = True,
        verify_checksum: bool = True,
        max_length: int = 256,
    ) -> None:
        self.model_dir: Path | None = Path(model_dir) if model_dir else None
        self.repo_id = repo_id
        self.prefer_int8 = prefer_int8
        self.verify_checksum = verify_checksum
        self.max_length = max_length

        self.session: Any = None
        self.tokenizer: Any = None
        self.labels: tuple[str, ...] = LABELS
        self.temperature: float = 1.0
        self.alert_threshold: float = 0.45
        self.active_mode: str = "heuristic_fallback"
        self.model_file: Path | None = None
        self.sha256_verified: bool = False
        self.load_error: str | None = None

        self._load()

    def _resolve_model_dir(self) -> Path | None:
        if self.model_dir and self.model_dir.is_dir():
            return self.model_dir
        if self.repo_id:
            from huggingface_hub import snapshot_download

            downloaded = snapshot_download(
                repo_id=self.repo_id,
                allow_patterns=[
                    "*.onnx",
                    "*.sha256",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.txt",
                    "special_tokens_map.json",
                    "calibration.json",
                    "taxonomy.json",
                ],
            )
            return Path(downloaded)
        return None

    def _load(self) -> None:
        try:
            resolved = self._resolve_model_dir()
            if resolved is None:
                self.load_error = "Diretório ou repositório de modelo não informado."
                return

            candidates = (
                ("model_int8.onnx", "model.onnx", "model_fp32.onnx")
                if self.prefer_int8
                else ("model_fp32.onnx", "model.onnx", "model_int8.onnx")
            )
            onnx_path = next(
                (resolved / name for name in candidates if (resolved / name).is_file()), None
            )
            if onnx_path is None:
                self.load_error = f"Nenhum arquivo ONNX encontrado em {resolved}."
                return

            checksum_path = Path(f"{onnx_path}.sha256")
            if self.verify_checksum and checksum_path.is_file():
                if not verify_file_sha256(onnx_path, checksum_path):
                    self.load_error = (
                        f"Falha na verificação SHA-256 de {onnx_path.name} (fail-closed)."
                    )
                    logger.error(self.load_error)
                    return
                self.sha256_verified = True

            calib_path = resolved / "calibration.json"
            if calib_path.is_file():
                calib = json.loads(calib_path.read_text(encoding="utf-8"))
                self.temperature = float(calib.get("temperature", 1.0))
                self.alert_threshold = float(calib.get("alert_threshold", 0.45))
                if isinstance(calib.get("id2label"), dict):
                    ordered = sorted(
                        ((int(k), str(v)) for k, v in calib["id2label"].items()),
                        key=lambda x: x[0],
                    )
                    self.labels = tuple(lbl for _, lbl in ordered)

            import onnxruntime as ort
            from tokenizers import Tokenizer

            tokenizer_path = resolved / "tokenizer.json"
            if not tokenizer_path.is_file():
                self.load_error = f"tokenizer.json ausente em {resolved}."
                return

            tok = Tokenizer.from_file(str(tokenizer_path))
            tok.enable_truncation(max_length=self.max_length)
            tok.enable_padding(pad_id=0, pad_token="[PAD]")

            session_opts = ort.SessionOptions()
            session_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(onnx_path),
                sess_options=session_opts,
                providers=["CPUExecutionProvider"],
            )
            self.tokenizer = tok
            self.model_file = onnx_path
            self.active_mode = f"onnx ({onnx_path.name})"
            self.load_error = None
        except Exception as exc:
            self.load_error = f"Falha ao carregar ONNX: {exc}"
            logger.warning("%s. Ativando fallback heurístico defensivo.", self.load_error)
            self.session = None
            self.tokenizer = None
            self.active_mode = "heuristic_fallback"

    def predict(self, text: str) -> RiskAssessment:
        """Analisa uma única mensagem e retorna avaliação probabilística."""
        return self.predict_batch([text])[0]

    def predict_with_probs(self, text: str) -> tuple[RiskAssessment, list[float]]:
        """Analisa uma única mensagem e retorna `(RiskAssessment, probs_13_classes)` exatas."""
        if self.session is None or self.tokenizer is None:
            res = heuristic_fallback(text, alert_threshold=self.alert_threshold)
            return res, _one_hot_soft(res.predicted_label, res.confidence, self.labels)

        import numpy as np

        normalized = normalize_text(text)
        sig = extract_signals(text)
        enc = self.tokenizer.encode(normalized)
        input_names = {inp.name for inp in self.session.get_inputs()}
        feed: dict[str, Any] = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)

        logits = self.session.run(None, feed)[0][0]
        probs = softmax([float(x) for x in logits], temperature=self.temperature)
        assessment = assess_risk(
            probs,
            self.labels,
            signals=sig,
            alert_threshold=self.alert_threshold,
            source=self.active_mode,
        )
        return assessment, probs

    def predict_batch(self, texts: list[str]) -> list[RiskAssessment]:
        """Analisa um lote de mensagens em CPU via ONNX (ou fallback heurístico)."""
        if self.session is None or self.tokenizer is None:
            return [heuristic_fallback(t, alert_threshold=self.alert_threshold) for t in texts]

        import numpy as np

        normalized = [normalize_text(t) for t in texts]
        signals_list = [extract_signals(t) for t in texts]
        encodings = self.tokenizer.encode_batch(normalized)

        input_names = {inp.name for inp in self.session.get_inputs()}
        feed: dict[str, Any] = {
            "input_ids": np.array([enc.ids for enc in encodings], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask for enc in encodings], dtype=np.int64),
        }
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.array([enc.type_ids for enc in encodings], dtype=np.int64)

        logits_batch = self.session.run(None, feed)[0]
        results: list[RiskAssessment] = []
        for logits, sig in zip(logits_batch, signals_list, strict=True):
            probs = softmax([float(x) for x in logits], temperature=self.temperature)
            results.append(
                assess_risk(
                    probs,
                    self.labels,
                    signals=sig,
                    alert_threshold=self.alert_threshold,
                    source=self.active_mode,
                )
            )
        return results

    def status_dict(self) -> dict[str, object]:
        """Retorna estado operacional seguro (sem segredos) para endpoints de health."""
        return {
            "active_mode": self.active_mode,
            "onnx_loaded": self.session is not None,
            "model_file": self.model_file.name if self.model_file else None,
            "sha256_verified": self.sha256_verified,
            "temperature": self.temperature,
            "alert_threshold": self.alert_threshold,
            "error": self.load_error,
        }
