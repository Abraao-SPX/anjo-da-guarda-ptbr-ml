"""Anjo da Guarda PT-BR: detecção probabilística de sinais de golpes em português."""

from anjo_da_guarda.calibration import RiskAssessment, assess_risk
from anjo_da_guarda.preprocessing import TextSignals, extract_signals, normalize_text
from anjo_da_guarda.taxonomy import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    TAXONOMY,
    LabelMetadata,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ID2LABEL",
    "LABEL2ID",
    "LABELS",
    "TAXONOMY",
    "LabelMetadata",
    "RiskAssessment",
    "TextSignals",
    "assess_risk",
    "extract_signals",
    "normalize_text",
]
