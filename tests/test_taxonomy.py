"""Testes da taxonomia canônica de 13 classes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from anjo_da_guarda.taxonomy import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    SAFE_LABELS,
    TAXONOMY,
    export_taxonomy_json,
    get_label_metadata,
)


def test_taxonomy_has_13_unique_classes() -> None:
    assert len(TAXONOMY) == 13
    assert len(LABELS) == 13
    assert [item.id for item in TAXONOMY] == list(range(13))
    assert len(set(LABELS)) == 13


def test_bidirectional_label_mappings() -> None:
    for idx, label in enumerate(LABELS):
        assert LABEL2ID[label] == idx
        assert ID2LABEL[idx] == label


def test_metadata_completeness_and_safe_labels() -> None:
    valid_tiers = {"BAIXO", "MODERADO", "ALTO", "CRITICO"}
    assert SAFE_LABELS == frozenset({"NORMAL"})
    for item in TAXONOMY:
        assert item.risk_tier in valid_tiers
        assert item.display_name_pt.strip()
        assert item.description_pt.strip()
        assert item.guidance_pt.strip()


def test_get_label_metadata_invalid() -> None:
    with pytest.raises(ValueError):
        get_label_metadata("CLASSE_INEXISTENTE")


def test_export_taxonomy_json(tmp_path: Path) -> None:
    out = export_taxonomy_json(tmp_path / "taxonomy.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["num_labels"] == 13
    assert data["label2id"]["NORMAL"] == 0
    assert data["id2label"]["12"] == "SONDAGEM_FINANCEIRA"
