"""Analytics estatístico para ML: EDA formal (IQR/outliers), tuning de limiar, McNemar e Bootstrap."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from anjo_da_guarda.calibration import assess_risk
from anjo_da_guarda.dataset import DatasetRecord
from anjo_da_guarda.preprocessing import normalize_text
from anjo_da_guarda.taxonomy import LABELS


@dataclass(frozen=True)
class WordLengthStats:
    """Estatísticas descritivas de comprimento (em palavras) incluindo outliers via IQR de Tukey."""

    min_words: int
    q1: float
    median: float
    q3: float
    iqr: float
    p95: float
    max_words: int
    mean: float
    outlier_count: int
    outlier_ratio: float


@dataclass(frozen=True)
class DatasetEdaReport:
    """Relatório completo de Análise Exploratória de Dados (EDA)."""

    total_records: int
    class_counts: dict[str, int]
    class_ratios: dict[str, float]
    imbalance_ratio: float
    register_counts: dict[str, int]
    unique_scenarios_per_class: dict[str, int]
    hard_negatives_in_normal: int
    hard_negative_ratio_in_normal: float
    word_length: WordLengthStats

    def to_dict(self) -> dict[str, object]:
        """Serializa o relatório EDA em dicionário compatível com JSON."""
        return asdict(self)


@dataclass(frozen=True)
class ThresholdSearchResult:
    """Resultado da busca de `alert_threshold` equilibrando F1 de golpe e FPR em hard negatives."""

    best_threshold: float
    scam_f1: float
    scam_precision: float
    scam_recall: float
    hard_negative_fpr: float
    satisfied_fpr_cap: bool
    candidates: list[dict[str, float]]


@dataclass(frozen=True)
class McNemarResult:
    """Resultado do teste pareado de McNemar entre dois classificadores."""

    b_a_right_b_wrong: int
    c_a_wrong_b_right: int
    chi2_corrected: float
    p_value: float
    is_significant: bool
    method: str


@dataclass(frozen=True)
class BootstrapF1Result:
    """Resultado do teste de bootstrap pareado para diferença de Macro-F1 (B - A)."""

    macro_f1_a: float
    macro_f1_b: float
    delta_macro_f1: float
    ci_95_low: float
    ci_95_high: float
    p_value: float
    is_significant: bool
    n_bootstrap: int


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Calcula percentil linear (0..100) em lista já ordenada."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(sorted_vals[low])
    weight = pos - low
    return float(sorted_vals[low]) * (1.0 - weight) + float(sorted_vals[high]) * weight


def compute_dataset_eda(records: Sequence[DatasetRecord]) -> DatasetEdaReport:
    """Calcula estatísticas formais de EDA (distribuições, desbalanceamento, cenários e outliers)."""
    if not records:
        empty_len = WordLengthStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0, 0.0)
        return DatasetEdaReport(
            total_records=0,
            class_counts={lbl: 0 for lbl in LABELS},
            class_ratios={lbl: 0.0 for lbl in LABELS},
            imbalance_ratio=0.0,
            register_counts={},
            unique_scenarios_per_class={lbl: 0 for lbl in LABELS},
            hard_negatives_in_normal=0,
            hard_negative_ratio_in_normal=0.0,
            word_length=empty_len,
        )

    class_counts: Counter[str] = Counter()
    register_counts: Counter[str] = Counter()
    scenarios_by_class: dict[str, set[str]] = defaultdict(set)
    hard_neg_normal = 0
    lengths: list[int] = []

    for rec in records:
        class_counts[rec.label] += 1
        register_counts[rec.register] += 1
        scenarios_by_class[rec.label].add(rec.scenario_id)
        if rec.label == "NORMAL" and rec.is_hard_negative:
            hard_neg_normal += 1
        lengths.append(len(normalize_text(rec.text).split()))

    total = len(records)
    nonzero_counts = [c for c in class_counts.values() if c > 0]
    imbalance_ratio = round(max(nonzero_counts) / min(nonzero_counts), 3) if nonzero_counts else 0.0

    sorted_lens = sorted(lengths)
    q1 = _percentile(sorted_lens, 25.0)
    median = _percentile(sorted_lens, 50.0)
    q3 = _percentile(sorted_lens, 75.0)
    iqr = q3 - q1
    p95 = _percentile(sorted_lens, 95.0)
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    outliers = sum(1 for val in sorted_lens if val < lower_fence or val > upper_fence)

    normal_total = class_counts["NORMAL"]
    hn_ratio = round(hard_neg_normal / normal_total, 4) if normal_total else 0.0

    return DatasetEdaReport(
        total_records=total,
        class_counts={lbl: class_counts[lbl] for lbl in LABELS},
        class_ratios={lbl: round(class_counts[lbl] / total, 4) for lbl in LABELS},
        imbalance_ratio=imbalance_ratio,
        register_counts=dict(sorted(register_counts.items())),
        unique_scenarios_per_class={lbl: len(scenarios_by_class[lbl]) for lbl in LABELS},
        hard_negatives_in_normal=hard_neg_normal,
        hard_negative_ratio_in_normal=hn_ratio,
        word_length=WordLengthStats(
            min_words=sorted_lens[0],
            q1=round(q1, 2),
            median=round(median, 2),
            q3=round(q3, 2),
            iqr=round(iqr, 2),
            p95=round(p95, 2),
            max_words=sorted_lens[-1],
            mean=round(sum(sorted_lens) / total, 2),
            outlier_count=outliers,
            outlier_ratio=round(outliers / total, 4),
        ),
    )


def render_eda_markdown(report: DatasetEdaReport) -> str:
    """Formata um `DatasetEdaReport` em Markdown pronto para notebooks ou docs."""
    wl = report.word_length
    lines = [
        "## Análise Exploratória de Dados (EDA)",
        "",
        f"- **Total de registros:** `{report.total_records}`",
        f"- **Razão de desbalanceamento (max/min):** `{report.imbalance_ratio:.2f}x`",
        f"- **Hard negatives em `NORMAL`:** `{report.hard_negatives_in_normal}` ({report.hard_negative_ratio_in_normal * 100:.1f}%)",
        (
            f"- **Comprimento (palavras):** min=`{wl.min_words}` | Q1=`{wl.q1}` | "
            f"mediana=`{wl.median}` | Q3=`{wl.q3}` | IQR=`{wl.iqr}` | P95=`{wl.p95}` | "
            f"max=`{wl.max_words}` | média=`{wl.mean}`"
        ),
        f"- **Outliers de comprimento (Tukey 1.5×IQR):** `{wl.outlier_count}` ({wl.outlier_ratio * 100:.2f}%)",
        "",
        "### Distribuição por Classe",
        "",
        "| Classe | Qtd | % | Cenários únicos |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for lbl in LABELS:
        lines.append(
            f"| `{lbl}` | {report.class_counts[lbl]} | {report.class_ratios[lbl] * 100:.2f}% | "
            f"{report.unique_scenarios_per_class[lbl]} |"
        )
    if report.register_counts:
        lines.extend(
            [
                "",
                "### Distribuição por Registro Linguístico",
                "",
                "| Registro | Qtd |",
                "| :--- | :---: |",
            ]
        )
        for reg, count in report.register_counts.items():
            lines.append(f"| `{reg}` | {count} |")
    return "\n".join(lines) + "\n"


def optimize_alert_threshold(
    probs_list: Sequence[Sequence[float]],
    true_labels: Sequence[str],
    labels: Sequence[str] = LABELS,
    *,
    is_hard_negative: Sequence[bool] | None = None,
    thresholds: Sequence[float] | None = None,
    max_hn_fpr: float = 0.05,
) -> ThresholdSearchResult:
    """Busca o melhor `alert_threshold` priorizando F1 de golpe sob teto de FPR em hard negatives."""
    if len(probs_list) != len(true_labels) or not probs_list:
        raise ValueError("probs_list e true_labels devem ter o mesmo tamanho e não ser vazios.")
    hn_flags = (
        list(is_hard_negative) if is_hard_negative is not None else [False] * len(true_labels)
    )
    if len(hn_flags) != len(true_labels):
        raise ValueError("is_hard_negative deve ter o mesmo comprimento que true_labels.")

    grid = (
        list(thresholds)
        if thresholds is not None
        else [round(0.30 + 0.05 * i, 2) for i in range(12)]
    )

    candidates: list[dict[str, float]] = []
    for thr in grid:
        tp = fp = fn = hn_total = hn_fp = 0
        for probs, true_lbl, is_hn in zip(probs_list, true_labels, hn_flags, strict=True):
            assessment = assess_risk(probs, labels, alert_threshold=thr)
            is_scam_true = true_lbl != "NORMAL"
            alert = assessment.should_alert
            if is_scam_true and alert:
                tp += 1
            elif (not is_scam_true) and alert:
                fp += 1
            elif is_scam_true and (not alert):
                fn += 1
            if (not is_scam_true) and is_hn:
                hn_total += 1
                if alert:
                    hn_fp += 1

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        hn_fpr = (hn_fp / hn_total) if hn_total else 0.0

        candidates.append(
            {
                "threshold": float(thr),
                "scam_f1": round(f1, 4),
                "scam_precision": round(precision, 4),
                "scam_recall": round(recall, 4),
                "hard_negative_fpr": round(hn_fpr, 4),
            }
        )

    feasible = [c for c in candidates if c["hard_negative_fpr"] <= max_hn_fpr]
    satisfied_cap = bool(feasible)
    pool = feasible if feasible else candidates
    best = max(pool, key=lambda c: (c["scam_f1"], -c["hard_negative_fpr"], c["scam_recall"]))

    return ThresholdSearchResult(
        best_threshold=best["threshold"],
        scam_f1=best["scam_f1"],
        scam_precision=best["scam_precision"],
        scam_recall=best["scam_recall"],
        hard_negative_fpr=best["hard_negative_fpr"],
        satisfied_fpr_cap=satisfied_cap,
        candidates=candidates,
    )


def _exact_binomial_two_sided_pvalue(k: int, n: int) -> float:
    """Calcula p-valor exato bilateral para Binomial(n, p=0.5)."""
    if n <= 0:
        return 1.0
    tail_k = min(k, n - k)
    prob_sum = sum(math.comb(n, i) for i in range(tail_k + 1)) / (2**n)
    return min(1.0, 2.0 * prob_sum)


def mcnemar_test(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    *,
    alpha: float = 0.05,
) -> McNemarResult:
    """Executa teste pareado de McNemar comparando acertos de A e B sobre os mesmos exemplos."""
    if not (len(y_true) == len(pred_a) == len(pred_b)) or not y_true:
        raise ValueError("y_true, pred_a e pred_b devem ter o mesmo tamanho e não ser vazios.")

    b = 0  # A acerta, B erra
    c = 0  # A erra, B acerta
    for truth, pa, pb in zip(y_true, pred_a, pred_b, strict=True):
        a_ok = pa == truth
        b_ok = pb == truth
        if a_ok and not b_ok:
            b += 1
        elif (not a_ok) and b_ok:
            c += 1

    discordant = b + c
    if discordant == 0:
        return McNemarResult(0, 0, 0.0, 1.0, False, "exact_binomial")

    chi2 = ((abs(b - c) - 1.0) ** 2) / discordant if abs(b - c) >= 1 else 0.0
    if discordant < 25:
        p_val = _exact_binomial_two_sided_pvalue(min(b, c), discordant)
        method = "exact_binomial"
    else:
        p_val = math.erfc(math.sqrt(chi2 / 2.0))
        method = "chi2_continuity_corrected"

    return McNemarResult(
        b_a_right_b_wrong=b,
        c_a_wrong_b_right=c,
        chi2_corrected=round(chi2, 4),
        p_value=round(p_val, 6),
        is_significant=p_val < alpha,
        method=method,
    )


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lbl and p != lbl)
        if tp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def paired_bootstrap_f1_test(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapF1Result:
    """Teste de bootstrap pareado para diferença de Macro-F1 (B - A)."""
    if not (len(y_true) == len(pred_a) == len(pred_b)) or not y_true:
        raise ValueError("y_true, pred_a e pred_b devem ter o mesmo tamanho e não ser vazios.")

    present_labels = sorted(set(y_true))
    f1_a = _macro_f1(y_true, pred_a, present_labels)
    f1_b = _macro_f1(y_true, pred_b, present_labels)
    delta_obs = f1_b - f1_a

    n = len(y_true)
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_bootstrap):
        idxs = [rng.randrange(n) for _ in range(n)]
        st = [y_true[i] for i in idxs]
        sa = [pred_a[i] for i in idxs]
        sb = [pred_b[i] for i in idxs]
        lbls = sorted(set(st))
        deltas.append(_macro_f1(st, sb, lbls) - _macro_f1(st, sa, lbls))

    deltas.sort()
    ci_low = _percentile(deltas, 2.5)
    ci_high = _percentile(deltas, 97.5)
    # p-valor bilateral centrado: proporção de reamostragens que cruzam zero
    prop_le = sum(1 for d in deltas if d <= 0.0) / n_bootstrap
    prop_ge = sum(1 for d in deltas if d >= 0.0) / n_bootstrap
    p_val = min(1.0, 2.0 * min(prop_le, prop_ge))

    return BootstrapF1Result(
        macro_f1_a=round(f1_a, 4),
        macro_f1_b=round(f1_b, 4),
        delta_macro_f1=round(delta_obs, 4),
        ci_95_low=round(ci_low, 4),
        ci_95_high=round(ci_high, 4),
        p_value=round(p_val, 6),
        is_significant=p_val < alpha,
        n_bootstrap=n_bootstrap,
    )
