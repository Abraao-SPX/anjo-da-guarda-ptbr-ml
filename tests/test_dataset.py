"""Testes de deduplicação, split por grupo e validação de dataset."""

from __future__ import annotations

from anjo_da_guarda.dataset import (
    DatasetRecord,
    deduplicate_records,
    group_stratified_split,
    text_fingerprint,
    validate_records,
)
from anjo_da_guarda.taxonomy import LABELS


def test_deduplicate_removes_exact_and_near_duplicates() -> None:
    records = [
        DatasetRecord("1", "Bom dia querida, vamos tomar café sábado?", "NORMAL", "s1"),
        DatasetRecord("2", "bom dia querida vamos tomar cafe sabado", "NORMAL", "s1"),
        DatasetRecord("3", "Bom dia querida, vamos tomar café sábado!", "NORMAL", "s1"),
        DatasetRecord("4", "Oi mae troquei de numero salva esse aqui", "FALSO_INTERMEDIARIO", "s2"),
    ]
    kept, removed = deduplicate_records(records, jaccard_threshold=0.82)
    assert len(kept) == 2
    assert removed == 2


def test_group_stratified_split_has_zero_overlap_and_all_labels() -> None:
    records: list[DatasetRecord] = []
    for lbl in LABELS:
        for grp_idx in range(4):
            for msg_idx in range(3):
                records.append(
                    DatasetRecord(
                        id=f"{lbl}-{grp_idx}-{msg_idx}",
                        text=f"Exemplo único {lbl} cenário {grp_idx} variação {msg_idx} com texto diferente",
                        label=lbl,
                        scenario_id=f"{lbl}_sc_{grp_idx}",
                        is_hard_negative=(lbl == "NORMAL" and grp_idx == 0),
                    )
                )

    train, val, test = group_stratified_split(records, val_ratio=0.25, test_ratio=0.25, seed=42)
    train_fp = {text_fingerprint(r.text) for r in train}
    val_fp = {text_fingerprint(r.text) for r in val}
    test_fp = {text_fingerprint(r.text) for r in test}

    assert train_fp.isdisjoint(val_fp)
    assert train_fp.isdisjoint(test_fp)
    assert val_fp.isdisjoint(test_fp)
    assert {r.label for r in train} == set(LABELS)
    assert {r.label for r in val} == set(LABELS)
    assert {r.label for r in test} == set(LABELS)

    # Verifica que nenhum scenario_id vazou entre splits
    assert {r.scenario_id for r in train}.isdisjoint({r.scenario_id for r in test})
    assert {r.scenario_id for r in train}.isdisjoint({r.scenario_id for r in val})


def test_validate_records_catches_pii() -> None:
    records = [
        DatasetRecord("1", "Contato real: maria@gmail.com", lbl, f"s-{lbl}")
        if lbl == "NORMAL"
        else DatasetRecord(f"r-{lbl}", f"Mensagem de teste para {lbl}", lbl, f"s-{lbl}")
        for lbl in LABELS
    ]
    report = validate_records(records)
    assert not report.is_valid
    assert any("PII" in err for err in report.errors)
