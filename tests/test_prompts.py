"""Testes do catálogo de cenários e geração de prompts PT-BR."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from anjo_da_guarda.prompts import (
    REGISTER_INSTRUCTIONS,
    build_generation_prompt,
    load_scenarios,
    parse_generated_messages,
)
from anjo_da_guarda.taxonomy import LABELS

SCENARIOS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "scenarios" / "scam_scenarios_ptbr.json"
)


def test_scenarios_cover_all_13_classes_with_depth() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    counts = Counter(s.label for s in scenarios)
    assert len(scenarios) >= 65
    for lbl in LABELS:
        assert counts[lbl] >= 5, f"Classe {lbl} possui apenas {counts[lbl]} cenários."
    hard_neg_normal = sum(1 for s in scenarios if s.label == "NORMAL" and s.is_hard_negative)
    assert hard_neg_normal >= 6


def test_build_prompt_all_registers() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    sample = scenarios[0]
    for register in REGISTER_INSTRUCTIONS:
        sys_p, usr_p = build_generation_prompt(sample, register=register, n_messages=8)
        assert "ZERO dados pessoais reais" in sys_p
        assert "8 mensagens" in usr_p


def test_build_prompt_varies_across_batches() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    sample = scenarios[0]
    prompts = {
        build_generation_prompt(sample, register="whatsapp_informal", n_messages=10, batch_index=i)[
            1
        ]
        for i in range(6)
    }
    assert len(prompts) == 6


def test_parse_generated_messages_handles_think_and_fences() -> None:
    raw = '<think>raciocinio</think>\n```json\n["Primeira msg", "Segunda msg", ""]\n```'
    parsed = parse_generated_messages(raw)
    assert parsed == ["Primeira msg", "Segunda msg"]
