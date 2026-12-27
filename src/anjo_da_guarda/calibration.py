"""Calibração probabilística (Temperature Scaling, ECE) e avaliação de risco."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from anjo_da_guarda.preprocessing import TextSignals
from anjo_da_guarda.taxonomy import LABELS, RiskTier, get_label_metadata


@dataclass(frozen=True)
class ClassProbability:
    """Probabilidade calibrada de uma classe."""

    label: str
    display_name_pt: str
    probability: float
    percent: float


@dataclass(frozen=True)
class RiskAssessment:
    """Saída estruturada, probabilística e não-acusatória da análise."""

    predicted_label: str
    display_name_pt: str
    confidence: float
    confidence_percent: float
    scam_probability: float
    should_alert: bool
    risk_tier: RiskTier
    top_k: list[ClassProbability]
    signals: TextSignals
    summary_pt: str
    guidance_pt: str
    source: str = "model"

    def to_dict(self) -> dict[str, object]:
        """Serializa o resultado completo para JSON (API v2, CLI e logs anônimos)."""
        return {
            "predicted_label": self.predicted_label,
            "display_name_pt": self.display_name_pt,
            "confidence": round(self.confidence, 6),
            "confidence_percent": round(self.confidence_percent, 2),
            "scam_probability": round(self.scam_probability, 6),
            "scam_probability_percent": round(self.scam_probability * 100.0, 2),
            "should_alert": self.should_alert,
            "risk_tier": self.risk_tier,
            "top_k": [asdict(item) for item in self.top_k],
            "signals": self.signals.to_dict(),
            "active_signals_pt": self.signals.active_labels_pt(),
            "summary_pt": self.summary_pt,
            "guidance_pt": self.guidance_pt,
            "source": self.source,
        }

    def to_beyondtime_v1_dict(self) -> dict[str, object]:
        """Mantém compatibilidade exata com `POST /analisar` do BeyondTime v1."""
        return {
            "intencao": self.predicted_label,
            "certeza_percentual": round(self.confidence_percent, 2),
        }


def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Calcula softmax estável numericamente com Temperature Scaling."""
    if temperature <= 0:
        raise ValueError("A temperatura deve ser estritamente positiva.")
    scaled = [float(x) / float(temperature) for x in logits]
    max_val = max(scaled)
    exps = [math.exp(x - max_val) for x in scaled]
    total = sum(exps)
    return [val / total for val in exps]


def negative_log_likelihood(
    logits_list: Sequence[Sequence[float]],
    true_ids: Sequence[int],
    temperature: float = 1.0,
) -> float:
    """Calcula a NLL média (cross-entropy) para um conjunto de logits e rótulos verdadeiros."""
    if len(logits_list) != len(true_ids) or not logits_list:
        raise ValueError("logits_list e true_ids devem ter o mesmo tamanho e não ser vazios.")
    eps = 1e-12
    loss_sum = 0.0
    for logits, target in zip(logits_list, true_ids, strict=True):
        probs = softmax(logits, temperature=temperature)
        loss_sum -= math.log(max(probs[target], eps))
    return loss_sum / len(logits_list)


def fit_temperature(
    logits_list: Sequence[Sequence[float]],
    true_ids: Sequence[int],
    *,
    min_temp: float = 0.25,
    max_temp: float = 5.0,
    steps: int = 40,
) -> float:
    """Ajusta temperatura escalar T minimizando NLL via busca em grade + refinamento áureo."""
    if len(logits_list) != len(true_ids) or not logits_list:
        raise ValueError("logits_list e true_ids devem ter o mesmo tamanho e não ser vazios.")

    # Busca grosseira para evitar mínimos locais estranhos
    best_t = 1.0
    best_loss = negative_log_likelihood(logits_list, true_ids, temperature=best_t)
    grid_step = (max_temp - min_temp) / max(steps, 1)
    for i in range(steps + 1):
        candidate = min_temp + i * grid_step
        loss = negative_log_likelihood(logits_list, true_ids, temperature=candidate)
        if loss < best_loss:
            best_loss = loss
            best_t = candidate

    # Refinamento por busca da seção áurea no entorno do melhor ponto
    left = max(min_temp, best_t - grid_step)
    right = min(max_temp, best_t + grid_step)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = right - inv_phi * (right - left)
    d = left + inv_phi * (right - left)
    fc = negative_log_likelihood(logits_list, true_ids, temperature=c)
    fd = negative_log_likelihood(logits_list, true_ids, temperature=d)
    for _ in range(30):
        if fc < fd:
            right = d
            d = c
            fd = fc
            c = right - inv_phi * (right - left)
            fc = negative_log_likelihood(logits_list, true_ids, temperature=c)
        else:
            left = c
            c = d
            fc = fd
            d = left + inv_phi * (right - left)
            fd = negative_log_likelihood(logits_list, true_ids, temperature=d)
    return round((left + right) / 2.0, 4)


def expected_calibration_error(
    probs_list: Sequence[Sequence[float]],
    true_ids: Sequence[int],
    n_bins: int = 15,
) -> float:
    """Calcula o Expected Calibration Error (ECE) sobre predições multiclasse."""
    if len(probs_list) != len(true_ids) or not probs_list:
        raise ValueError("probs_list e true_ids devem ter o mesmo tamanho e não ser vazios.")
    total = len(probs_list)
    ece = 0.0
    for bin_idx in range(n_bins):
        low = bin_idx / n_bins
        high = (bin_idx + 1) / n_bins
        bucket = []
        for probs, true_id in zip(probs_list, true_ids, strict=True):
            pred_id = max(range(len(probs)), key=probs.__getitem__)
            conf = float(probs[pred_id])
            in_bin = (low <= conf <= high) if bin_idx == 0 else (low < conf <= high)
            if in_bin:
                bucket.append((conf, 1.0 if pred_id == true_id else 0.0))
        if bucket:
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            avg_acc = sum(a for _, a in bucket) / len(bucket)
            ece += (len(bucket) / total) * abs(avg_acc - avg_conf)
    return round(ece, 6)


def assess_risk(
    probs: Sequence[float],
    labels: Sequence[str] = LABELS,
    *,
    signals: TextSignals | None = None,
    alert_threshold: float = 0.45,
    scam_alert_threshold: float = 0.78,
    top_n: int = 3,
    source: str = "model",
) -> RiskAssessment:
    """Converte probabilidades calibradas em avaliação probabilística e não-acusatória."""
    if len(probs) != len(labels):
        raise ValueError("probs e labels devem ter o mesmo comprimento.")
    if not probs:
        raise ValueError("probs não pode ser vazio.")

    active_signals = signals if signals is not None else TextSignals()
    pairs = sorted(zip(labels, [float(p) for p in probs], strict=True), key=lambda x: -x[1])
    predicted_label, confidence = pairs[0]

    prob_by_label = dict(pairs)
    normal_prob = prob_by_label.get("NORMAL", 0.0)
    scam_probability = max(0.0, min(1.0, 1.0 - normal_prob))

    should_alert = (predicted_label != "NORMAL" and confidence >= alert_threshold) or (
        predicted_label == "NORMAL"
        and scam_probability >= scam_alert_threshold
        and normal_prob < 0.35
    )

    meta = get_label_metadata(predicted_label)
    if not should_alert:
        risk_tier: RiskTier = "BAIXO"
    elif predicted_label == "NORMAL":
        # Sinal agregado de risco mesmo quando NORMAL vence no topo
        risk_tier = "MODERADO"
    else:
        risk_tier = meta.risk_tier

    top_k = [
        ClassProbability(
            label=lbl,
            display_name_pt=get_label_metadata(lbl).display_name_pt,
            probability=round(prob, 6),
            percent=round(prob * 100.0, 2),
        )
        for lbl, prob in pairs[: max(1, top_n)]
    ]

    if should_alert and predicted_label != "NORMAL":
        summary_pt = (
            f"Encontramos possíveis sinais associados a {meta.display_name_pt} "
            f"(probabilidade estimada: {confidence * 100:.1f}%). Isso não confirma fraude, "
            "mas recomenda atenção antes de agir."
        )
        guidance_pt = meta.guidance_pt
    elif should_alert and predicted_label == "NORMAL":
        second_meta = get_label_metadata(pairs[1][0]) if len(pairs) > 1 else meta
        summary_pt = (
            "A mensagem parece majoritariamente comum, mas apresenta sinais divididos "
            f"com {second_meta.display_name_pt} (probabilidade agregada de risco: "
            f"{scam_probability * 100:.1f}%). Vale revisar com calma."
        )
        guidance_pt = second_meta.guidance_pt
    else:
        summary_pt = (
            "Não foram encontrados sinais fortes de golpe neste texto "
            f"(probabilidade estimada de conversa habitual: {normal_prob * 100:.1f}%)."
        )
        guidance_pt = get_label_metadata("NORMAL").guidance_pt

    return RiskAssessment(
        predicted_label=predicted_label,
        display_name_pt=meta.display_name_pt,
        confidence=confidence,
        confidence_percent=confidence * 100.0,
        scam_probability=scam_probability,
        should_alert=should_alert,
        risk_tier=risk_tier,
        top_k=top_k,
        signals=active_signals,
        summary_pt=summary_pt,
        guidance_pt=guidance_pt,
        source=source,
    )
