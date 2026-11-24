"""Análise espectral unilateral (FFT) em dBFS com detecção de pico."""

from .spectrum import SpectrumResult, compute_oscilloscope_spectrum

__all__ = [
    "SpectrumResult",
    "compute_oscilloscope_spectrum",
]
