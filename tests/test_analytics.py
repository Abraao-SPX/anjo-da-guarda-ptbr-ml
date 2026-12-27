"""Testes de EDA formal, tuning de limiar, McNemar e bootstrap pareado."""

from __future__ import annotations

from anjo_da_guarda.analytics import (
    compute_dataset_eda,
    mcnemar_test,
    optimize_alert_threshold,
    paired_bootstrap_f1_test,
    render_eda_markdown,
)
from anjo_da_guarda.dataset import DatasetRecord
from anjo_da_guarda.taxonomy import LABELS


def test_compute_dataset_eda_and_markdown() -> None:
    records = [
        DatasetRecord(
            "1", "bom dia querida", "NORMAL", "s1", "curta_direta", is_hard_negative=False
        ),
        DatasetRecord(
            "2",
            "fui no banco resolver o extrato do inss",
            "NORMAL",
            "s2",
            "whatsapp_informal",
            is_hard_negative=True,
        ),
        DatasetRecord(
            "3",
            "oi mae troquei de numero faz um pix agora mesmo por favor urgente",
            "FALSO_INTERMEDIARIO",
            "s3",
            "whatsapp_informal",
        ),
        DatasetRecord(
            "4",
            "texto " + "muito " * 40 + "longo outlier",
            "PEDIDO_DINHEIRO",
            "s4",
            "longa_storytelling",
        ),
    ]
    report = compute_dataset_eda(records)
    assert report.total_records == 4
    assert report.hard_negatives_in_normal == 1
    assert report.hard_negative_ratio_in_normal == 0.5
    assert report.word_length.outlier_count >= 1
    assert report.unique_scenarios_per_class["NORMAL"] == 2
    md = render_eda_markdown(report)
    assert "## Análise Exploratória de Dados (EDA)" in md
    assert "NORMAL" in md


def test_optimize_alert_threshold_respects_hard_neg_fpr() -> None:
    probs_list = []
    true_labels = []
    hn_flags = []
    # 5 hard negatives com probabilidade marginal de golpe (0.48)
    for _ in range(5):
        probs_list.append([0.52, 0.48] + [0.0] * (len(LABELS) - 2))
        true_labels.append("NORMAL")
        hn_flags.append(True)
    # 10 golpes claros (0.85)
    for _ in range(10):
        probs_list.append([0.10, 0.85] + [0.05 / (len(LABELS) - 2)] * (len(LABELS) - 2))
        true_labels.append("PEDIDO_DINHEIRO")
        hn_flags.append(False)

    res = optimize_alert_threshold(
        probs_list,
        true_labels,
        LABELS,
        is_hard_negative=hn_flags,
        max_hn_fpr=0.0,
    )
    assert res.satisfied_fpr_cap
    assert res.hard_negative_fpr == 0.0
    assert res.scam_f1 == 1.0


def test_mcnemar_and_bootstrap_detect_significant_gain() -> None:
    y_true = ["NORMAL"] * 15 + ["PEDIDO_DINHEIRO"] * 15
    # Modelo A erra 10 golpes; Modelo B acerta todos
    pred_a = ["NORMAL"] * 15 + ["NORMAL"] * 10 + ["PEDIDO_DINHEIRO"] * 5
    pred_b = list(y_true)

    mc = mcnemar_test(y_true, pred_a, pred_b)
    assert mc.b_a_right_b_wrong == 0
    assert mc.c_a_wrong_b_right == 10
    assert mc.is_significant

    mc_tie = mcnemar_test(y_true, pred_b, pred_b)
    assert not mc_tie.is_significant
    assert mc_tie.p_value == 1.0

    bs = paired_bootstrap_f1_test(y_true, pred_a, pred_b, n_bootstrap=400, seed=42)
    assert bs.delta_macro_f1 > 0.2
    assert bs.ci_95_low > 0.0
    assert bs.is_significant
