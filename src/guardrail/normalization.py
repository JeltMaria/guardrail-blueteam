"""Реэкспорт для обеспечения совместимости с общей реализацией нормализации."""

from common.normalization import (
    NormalizedText,
    SUSPICIOUS_CONTROLS,
    normalize_text,
)

__all__ = ["NormalizedText", "SUSPICIOUS_CONTROLS", "normalize_text"]
