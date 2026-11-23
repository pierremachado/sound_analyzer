"""Análise espectral unilateral (FFT) em dBFS e detecção de nota por harmônicas."""

from .harmonic_pitch import HarmonicPitchResult, estimate_harmonic_pitch
from .spectrum import SpectrumResult, compute_oscilloscope_spectrum

__all__ = [
    "HarmonicPitchResult",
    "SpectrumResult",
    "compute_oscilloscope_spectrum",
    "estimate_harmonic_pitch",
]
