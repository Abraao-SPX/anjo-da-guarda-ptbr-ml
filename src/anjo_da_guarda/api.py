"""Microsserviço FastAPI drop-in compatível com BeyondTime (`POST /analisar` e `POST /v2/analyze`)."""

from __future__ import annotations

import hmac
import os

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from anjo_da_guarda import __version__
from anjo_da_guarda.inference import AnjoDaGuardaPredictor
from anjo_da_guarda.preprocessing import normalize_text

ENABLE_API_DOCS = os.environ.get("ENABLE_API_DOCS", "false").lower() == "true"
INTERNAL_TOKEN = os.environ.get("ANTIFRAUD_INTERNAL_TOKEN", "").strip()
MODEL_DIR = os.environ.get("ANJO_MODEL_DIR", "").strip() or None
MODEL_REPO = os.environ.get("ANJO_MODEL_REPO", "").strip() or None

app = FastAPI(
    title="API Anjo da Guarda PT-BR",
    version=__version__,
    docs_url="/docs" if ENABLE_API_DOCS else None,
    redoc_url="/redoc" if ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_API_DOCS else None,
)

predictor = AnjoDaGuardaPredictor(model_dir=MODEL_DIR, repo_id=MODEL_REPO)


class MessagePayload(BaseModel):
    """Payload de entrada validado com limite de tamanho para proteção contra DoS."""

    texto: str = Field(..., min_length=1, max_length=4000)


def _check_auth(x_antifraud_token: str | None) -> None:
    expected = os.environ.get("ANTIFRAUD_INTERNAL_TOKEN", INTERNAL_TOKEN).strip()
    if expected:
        if not x_antifraud_token or not hmac.compare_digest(x_antifraud_token.strip(), expected):
            raise HTTPException(status_code=401, detail="Acesso interno não autorizado.")


def _apply_privacy_headers(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"


@app.get("/")
def root() -> dict[str, object]:
    """Resumo básico do serviço."""
    return {
        "service": "API Anjo da Guarda PT-BR",
        "version": __version__,
        "status": "online",
        "active_mode": predictor.active_mode,
    }


@app.get("/health")
def health() -> dict[str, object]:
    """Endpoint de saúde com detalhes de integridade do modelo."""
    status = predictor.status_dict()
    return {
        "status": "ok",
        "modo_ativo": status["active_mode"],
        "modelo_carregado": status["onnx_loaded"],
        "detalhes": status,
    }


@app.post("/analisar")
def analyze_v1(
    payload: MessagePayload,
    response: Response,
    x_antifraud_token: str | None = Header(default=None, alias="X-Antifraud-Token"),
) -> dict[str, object]:
    """Contrato v1 compatível com BeyondTime Java Risk Engine (sem ecoar o texto)."""
    _check_auth(x_antifraud_token)
    _apply_privacy_headers(response)
    if not normalize_text(payload.texto):
        raise HTTPException(
            status_code=422,
            detail="O texto informado não possui conteúdo válido para análise.",
        )
    result = predictor.predict(payload.texto)
    return result.to_beyondtime_v1_dict()


@app.post("/v2/analyze")
def analyze_v2(
    payload: MessagePayload,
    response: Response,
    x_antifraud_token: str | None = Header(default=None, alias="X-Antifraud-Token"),
) -> dict[str, object]:
    """Contrato v2 completo com top-3 probabilidades, risco agregado, sinais e orientação."""
    _check_auth(x_antifraud_token)
    _apply_privacy_headers(response)
    if not normalize_text(payload.texto):
        raise HTTPException(
            status_code=422,
            detail="O texto informado não possui conteúdo válido para análise.",
        )
    result = predictor.predict(payload.texto)
    return result.to_dict()
