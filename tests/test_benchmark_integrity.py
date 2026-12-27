"""Validação estrita de integridade do benchmark dourado adversarial (130 casos)."""

from __future__ import annotations

from pathlib import Path

from anjo_da_guarda.dataset import load_jsonl, text_fingerprint, validate_records
from anjo_da_guarda.taxonomy import LABELS

BENCHMARK_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "golden_adversarial_ptbr.jsonl"
)
BLIND_BENCHMARK_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "blind_stress_ptbr.jsonl"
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


def test_blind_stress_benchmark_integrity_and_disjoint() -> None:
    golden = load_jsonl(BENCHMARK_PATH)
    blind = load_jsonl(BLIND_BENCHMARK_PATH)
    assert len(blind) == 65

    report = validate_records(blind, mode="benchmark", allow_example_domains=False)
    assert report.is_valid, f"Erros no blind benchmark: {report.errors}"
    assert report.unique_fingerprints == 65
    assert report.hard_negatives_in_normal >= 4

    for lbl in LABELS:
        assert report.class_counts[lbl] == 5, f"Classe {lbl} deveria ter 5 casos no blind."

    golden_fps = {text_fingerprint(r.text) for r in golden}
    blind_fps = {text_fingerprint(r.text) for r in blind}
    assert golden_fps.isdisjoint(blind_fps)
