"""Análise espectral unilateral (FFT) em dBFS, STFT, pitch harmônico e detecção de acordes."""

from .chord_detector import ChordResult, DetectedNote, estimate_chord_notes, identify_chord_name
from .harmonic_pitch import HarmonicPitchResult, estimate_harmonic_pitch
from .spectrum import SpectrumResult, compute_oscilloscope_spectrum
from .stft import RollingStftBuffer, StftResult, compute_stft_spectrogram

__all__ = [
    "ChordResult",
    "DetectedNote",
    "HarmonicPitchResult",
    "RollingStftBuffer",
    "SpectrumResult",
    "StftResult",
    "compute_oscilloscope_spectrum",
    "compute_stft_spectrogram",
    "estimate_chord_notes",
    "estimate_harmonic_pitch",
    "identify_chord_name",
]
