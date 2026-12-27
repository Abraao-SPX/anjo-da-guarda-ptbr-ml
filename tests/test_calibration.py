"""Testes de Temperature Scaling, ECE e avaliação probabilística de risco."""

from __future__ import annotations

import math

from anjo_da_guarda.calibration import (
    assess_risk,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    softmax,
)
from anjo_da_guarda.taxonomy import LABELS


def test_softmax_sums_to_one() -> None:
    probs = softmax([2.0, 0.5, -1.0, 3.0], temperature=1.5)
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-9)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_fit_temperature_improves_overconfident_logits() -> None:
    # Logits propositalmente superconfiantes com ~25% de erro
    logits = [
        [6.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],  # erro
    ]
    labels = [0, 0, 0, 1]
    nll_before = negative_log_likelihood(logits, labels, temperature=1.0)
    ece_before = expected_calibration_error([softmax(x, 1.0) for x in logits], labels)

    temp = fit_temperature(logits, labels)
    nll_after = negative_log_likelihood(logits, labels, temperature=temp)
    ece_after = expected_calibration_error([softmax(x, temp) for x in logits], labels)

    assert temp > 1.0
    assert nll_after < nll_before
    assert ece_after <= ece_before


def test_assess_risk_normal_vs_alert() -> None:
    normal_probs = [0.85] + [0.15 / 12] * 12
    normal_res = assess_risk(normal_probs, LABELS)
    assert normal_res.predicted_label == "NORMAL"
    assert not normal_res.should_alert
    assert normal_res.risk_tier == "BAIXO"

    scam_probs = [0.05, 0.02, 0.80] + [0.13 / 10] * 10
    scam_res = assess_risk(scam_probs, LABELS)
    assert scam_res.predicted_label == "FALSO_INTERMEDIARIO"
    assert scam_res.should_alert
    assert scam_res.risk_tier == "CRITICO"
    assert len(scam_res.top_k) == 3
    assert "não confirma fraude" in scam_res.summary_pt

    # NORMAL vencendo com 38% e cauda espalhada nas 12 classes (62%) NÃO deve gerar falso alerta
    tail_normal_probs = [0.38] + [0.62 / 12] * 12
    tail_res = assess_risk(tail_normal_probs, LABELS)
    assert tail_res.predicted_label == "NORMAL"
    assert not tail_res.should_alert
    assert tail_res.risk_tier == "BAIXO"
