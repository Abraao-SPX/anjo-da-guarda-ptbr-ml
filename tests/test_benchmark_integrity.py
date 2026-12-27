"""Validação estrita de integridade do benchmark dourado adversarial (130 casos)."""

from __future__ import annotations

from pathlib import Path

from anjo_da_guarda.dataset import load_jsonl, validate_records
from anjo_da_guarda.taxonomy import LABELS

BENCHMARK_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "golden_adversarial_ptbr.jsonl"
)


def test_golden_benchmark_integrity() -> None:
    records = load_jsonl(BENCHMARK_PATH)
    assert len(records) == 130

    report = validate_records(records, mode="benchmark", allow_example_domains=False)
    assert report.is_valid, f"Erros no benchmark: {report.errors}"
    assert report.unique_fingerprints == 130
    assert report.hard_negatives_in_normal >= 6

    for lbl in LABELS:
        assert report.class_counts[lbl] == 10, f"Classe {lbl} deveria ter 10 casos."
