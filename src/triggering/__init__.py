"""Detecção de trigger automático para estabilização da forma de onda."""

from .trigger import TriggerResult, detect_signal_trigger

__all__ = [
    "TriggerResult",
    "detect_signal_trigger",
]
