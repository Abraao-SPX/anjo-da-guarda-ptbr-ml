"""Testes de inferência heurística, integridade SHA-256 e API FastAPI."""

from __future__ import annotations

from pathlib import Path

import pytest

from anjo_da_guarda.inference import (
    AnjoDaGuardaPredictor,
    compute_sha256,
    heuristic_fallback,
    verify_file_sha256,
)


def test_heuristic_handles_5_percent_and_obfuscation() -> None:
    inv = heuristic_fallback("Invista em cripto com lucro garantido de 5% ao dia")
    assert inv.predicted_label == "INVESTIMENTO_SUSPEITO"
    assert inv.should_alert

    obf = heuristic_fallback("m a n d a   u m   p.i.x   a g o r a")
    assert obf.should_alert
    assert obf.signals.has_spaced_obfuscation

    normal = heuristic_fallback("Filho, compra pão na volta que eu te faço um pix quando chegar")
    assert normal.predicted_label == "NORMAL"
    assert not normal.should_alert


def test_sha256_fail_closed_verification(tmp_path: Path) -> None:
    fake_model = tmp_path / "model_int8.onnx"
    fake_model.write_bytes(b"original-weights")
    checksum = tmp_path / "model_int8.onnx.sha256"
    checksum.write_text(f"{compute_sha256(fake_model)}  model_int8.onnx\n", encoding="utf-8")

    assert verify_file_sha256(fake_model, checksum)

    # Adultera o arquivo e exige recusa fail-closed
    fake_model.write_bytes(b"tampered-weights")
    assert not verify_file_sha256(fake_model, checksum)

    predictor = AnjoDaGuardaPredictor(model_dir=tmp_path, verify_checksum=True)
    assert predictor.session is None
    assert predictor.active_mode == "heuristic_fallback"
    assert predictor.load_error is not None
    assert "SHA-256" in predictor.load_error


def test_fastapi_endpoints_privacy_and_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from anjo_da_guarda import api as api_module

    monkeypatch.setenv("ANTIFRAUD_INTERNAL_TOKEN", "segredo-teste-123")
    client = TestClient(api_module.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Sem token -> 401
    unauth = client.post("/analisar", json={"texto": "Oi mãe, troquei de número"})
    assert unauth.status_code == 401

    # Token válido em /analisar (contrato BeyondTime v1 sem ecoar texto)
    secret_msg = "Oi mãe, troquei de número, paga esse boleto de 800 hoje"
    ok_v1 = client.post(
        "/analisar",
        headers={"X-Antifraud-Token": "segredo-teste-123"},
        json={"texto": secret_msg},
    )
    assert ok_v1.status_code == 200
    assert ok_v1.headers["cache-control"] == "no-store"
    assert "troquei de número" not in ok_v1.text
    assert ok_v1.json()["intencao"] == "FALSO_INTERMEDIARIO"

    # Endpoint v2 completo
    ok_v2 = client.post(
        "/v2/analyze",
        headers={"X-Antifraud-Token": "segredo-teste-123"},
        json={"texto": secret_msg},
    )
    assert ok_v2.status_code == 200
    body = ok_v2.json()
    assert body["predicted_label"] == "FALSO_INTERMEDIARIO"
    assert len(body["top_k"]) == 3
    assert "troquei de número" not in ok_v2.text
