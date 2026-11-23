"""Detecção de trigger e estimativa de período/fundamental."""

from .trigger import TriggerResult, detect_signal_trigger
from .period import PeriodResult, estimate_signal_period

__all__ = [
    "TriggerResult",
    "detect_signal_trigger",
    "PeriodResult",
    "estimate_signal_period",
]
