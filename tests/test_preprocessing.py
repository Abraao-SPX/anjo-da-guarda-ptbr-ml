"""Testes de pré-processamento seguro e extração de sinais."""

from __future__ import annotations

from anjo_da_guarda.preprocessing import (
    deobfuscate_for_heuristics,
    extract_signals,
    normalize_text,
)


def test_normalize_preserves_numbers_accents_and_case() -> None:
    raw = "R$ 1500 — 300 reais, 5% ao dia e 14º salário!"
    cleaned = normalize_text(raw)
    assert "1500" in cleaned
    assert "300 reais" in cleaned
    assert "5% ao dia" in cleaned
    assert "14º salário" in cleaned


def test_deobfuscate_does_not_corrupt_pure_numbers() -> None:
    out = deobfuscate_for_heuristics("R$ 1500 com lucro de 5% ao dia e 14º salário em 24h")
    assert "1500" in out
    assert "isoo" not in out
    assert "5% ao dia" in out
    assert "s%" not in out
    assert "14º" in out
    assert "iaº" not in out
    assert "24h" in out


def test_deobfuscate_resolves_spaced_and_leet_obfuscation() -> None:
    out_spaced = deobfuscate_for_heuristics("manda um p.i.x e passa o c-v-v agora")
    assert "pix" in out_spaced
    assert "cvv" in out_spaced

    out_leet = deobfuscate_for_heuristics("m4nd4 um p1x d3 qu1nh3nt0s")
    assert "manda" in out_leet
    assert "pix" in out_leet
    assert "quinh" in out_leet


def test_extract_signals_detects_evasion_and_urls() -> None:
    sig_zw = extract_signals("oi\u200btudo bem")
    assert sig_zw.has_zero_width

    sig_spaced = extract_signals("me manda um p.i.x agora")
    assert sig_spaced.has_spaced_obfuscation

    sig_leet = extract_signals("m4nd4 p1x rapido")
    assert sig_leet.has_leet_obfuscation

    sig_url = extract_signals("regularize em receita-regulariza.xyz")
    assert sig_url.has_url

    sig_clean = extract_signals("Paguei R$ 1500 no banco em 24h.")
    assert not sig_clean.has_leet_obfuscation
    assert not sig_clean.has_spaced_obfuscation
    assert not sig_clean.has_zero_width
    assert not sig_clean.has_url
