"""Avalia modelos (ONNX ou heurístico) no benchmark adversarial PT-BR."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from anjo_da_guarda.calibration import expected_calibration_error
from anjo_da_guarda.dataset import DatasetRecord, load_records
from anjo_da_guarda.inference import AnjoDaGuardaPredictor, heuristic_fallback
from anjo_da_guarda.taxonomy import LABEL2ID, LABELS


def _compute_metrics(
    records: list[DatasetRecord],
    preds: list[str],
    alerts: list[bool],
    probs_matrix: list[list[float]],
    latencies_ms: list[float],
) -> dict[str, object]:
    total = len(records)
    correct = sum(1 for r, p in zip(records, preds, strict=True) if r.label == p)
    accuracy = correct / total if total else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []
    weighted_f1_sum = 0.0
    for lbl in LABELS:
        tp = sum(1 for r, p in zip(records, preds, strict=True) if r.label == lbl and p == lbl)
        fp = sum(1 for r, p in zip(records, preds, strict=True) if r.label != lbl and p == lbl)
        fn = sum(1 for r, p in zip(records, preds, strict=True) if r.label == lbl and p != lbl)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        if support > 0:
            f1_scores.append(f1)
            weighted_f1_sum += f1 * support
        per_class[lbl] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    weighted_f1 = weighted_f1_sum / total if total else 0.0

    # Métricas binárias de detecção de alerta (scam vs NORMAL)
    bin_tp = sum(1 for r, a in zip(records, alerts, strict=True) if r.label != "NORMAL" and a)
    bin_fp = sum(1 for r, a in zip(records, alerts, strict=True) if r.label == "NORMAL" and a)
    bin_fn = sum(1 for r, a in zip(records, alerts, strict=True) if r.label != "NORMAL" and not a)
    scam_recall = bin_tp / (bin_tp + bin_fn) if (bin_tp + bin_fn) else 0.0
    scam_precision = bin_tp / (bin_tp + bin_fp) if (bin_tp + bin_fp) else 0.0

    hn_total = sum(1 for r in records if r.label == "NORMAL" and r.is_hard_negative)
    hn_fp = sum(
        1
        for r, a in zip(records, alerts, strict=True)
        if r.label == "NORMAL" and r.is_hard_negative and a
    )
    hn_fpr = hn_fp / hn_total if hn_total else 0.0

    true_ids = [LABEL2ID[r.label] for r in records]
    ece = expected_calibration_error(probs_matrix, true_ids, n_bins=10)

    confused: Counter[tuple[str, str]] = Counter()
    for r, p in zip(records, preds, strict=True):
        if r.label != p:
            confused[(r.label, p)] += 1

    sorted_lat = sorted(latencies_ms)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95_idx = min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))
    p95 = sorted_lat[p95_idx] if sorted_lat else 0.0

    return {
        "total_samples": total,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "binary_scam_recall": round(scam_recall, 4),
        "binary_scam_precision": round(scam_precision, 4),
        "hard_negative_fpr": round(hn_fpr, 4),
        "hard_negative_fp_count": f"{hn_fp}/{hn_total}",
        "ece": round(ece, 4),
        "latency_p50_ms": round(p50, 3),
        "latency_p95_ms": round(p95, 3),
        "top_confused_pairs": [
            {"true": t, "pred": p, "count": c} for (t, p), c in confused.most_common(10)
        ],
        "per_class": per_class,
    }


def _render_markdown(backend_name: str, metrics: dict[str, object]) -> str:
    lines = [
        f"## Resultado de Avaliação — `{backend_name}`",
        "",
        "| Métrica | Valor |",
        "| :--- | :---: |",
        f"| Amostras | {metrics['total_samples']} |",
        f"| Accuracy | {metrics['accuracy'] * 100:.2f}% |",
        f"| Macro-F1 (13 classes) | {metrics['macro_f1']:.4f} |",
        f"| Weighted-F1 | {metrics['weighted_f1']:.4f} |",
        f"| Recall Binário de Golpe | {metrics['binary_scam_recall'] * 100:.2f}% |",
        f"| Precision Binária de Golpe | {metrics['binary_scam_precision'] * 100:.2f}% |",
        f"| FPR em Hard Negatives (`NORMAL`) | {metrics['hard_negative_fpr'] * 100:.2f}% ({metrics['hard_negative_fp_count']}) |",
        f"| ECE (calibração) | {metrics['ece']:.4f} |",
        f"| Latência p50 / p95 | {metrics['latency_p50_ms']:.3f} ms / {metrics['latency_p95_ms']:.3f} ms |",
        "",
        "### Métricas por Classe",
        "",
        "| Classe | Precision | Recall | F1 | Support |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    per_class = metrics["per_class"]
    for lbl, row in per_class.items():
        lines.append(
            f"| `{lbl}` | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |"
        )
    return "\n".join(lines) + "\n"


def _probs_vector_from_assessment(predicted_label: str, confidence: float) -> list[float]:
    remainder = (1.0 - confidence) / max(len(LABELS) - 1, 1)
    return [confidence if lbl == predicted_label else remainder for lbl in LABELS]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Avalia o backend heurístico ou um modelo ONNX em um benchmark JSONL."
    )
    parser.add_argument(
        "--input",
        default="data/benchmarks/golden_adversarial_ptbr.jsonl",
        help="Arquivo JSONL/CSV de avaliação.",
    )
    parser.add_argument(
        "--backend",
        choices=("heuristic", "onnx"),
        default="heuristic",
        help="Backend de inferência a avaliar.",
    )
    parser.add_argument("--model-dir", default=None, help="Diretório local ONNX.")
    parser.add_argument("--repo-id", default=None, help="Repositório Hugging Face ONNX.")
    parser.add_argument("--output-json", default=None, help="Caminho opcional para saída JSON.")
    parser.add_argument(
        "--output-md", default=None, help="Caminho opcional para relatório Markdown."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_records(args.input)

    predictor: AnjoDaGuardaPredictor | None = None
    backend_name = "heuristic_fallback"
    if args.backend == "onnx":
        predictor = AnjoDaGuardaPredictor(model_dir=args.model_dir, repo_id=args.repo_id)
        if predictor.session is None:
            raise RuntimeError(
                f"Falha ao inicializar modelo ONNX ({predictor.load_error}). "
                "Instale extras [inference] e forneça --model-dir ou --repo-id válido."
            )
        backend_name = predictor.active_mode

    preds: list[str] = []
    alerts: list[bool] = []
    probs_matrix: list[list[float]] = []
    latencies_ms: list[float] = []

    for rec in records:
        t0 = time.perf_counter()
        if predictor is not None:
            result, full_probs = predictor.predict_with_probs(rec.text)
        else:
            result = heuristic_fallback(rec.text)
            full_probs = _probs_vector_from_assessment(result.predicted_label, result.confidence)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.append(result.predicted_label)
        alerts.append(result.should_alert)
        probs_matrix.append(full_probs)

    metrics = _compute_metrics(records, preds, alerts, probs_matrix, latencies_ms)
    print(f"Backend: {backend_name} | Arquivo: {args.input}")
    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}% | Macro-F1: {metrics['macro_f1']:.4f}")
    print(
        f"Scam Recall: {metrics['binary_scam_recall'] * 100:.2f}% | "
        f"Scam Precision: {metrics['binary_scam_precision'] * 100:.2f}% | "
        f"Hard-Neg FPR: {metrics['hard_negative_fpr'] * 100:.2f}% ({metrics['hard_negative_fp_count']})"
    )
    print(
        f"ECE: {metrics['ece']:.4f} | "
        f"Latência p50/p95: {metrics['latency_p50_ms']:.3f}/{metrics['latency_p95_ms']:.3f} ms"
    )
    if metrics["top_confused_pairs"]:
        print("Principais confusões (real -> predito):")
        for item in metrics["top_confused_pairs"]:
            print(f"  - {item['true']} -> {item['pred']}: {item['count']}")

    if args.output_json:
        target = Path(args.output_json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if args.output_md:
        target = Path(args.output_md)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_render_markdown(backend_name, metrics), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
