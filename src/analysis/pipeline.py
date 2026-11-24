"""Pipeline modular de análise de áudio sob demanda e perfis de desempenho.

Permite ativar ou pular individualmente estágios DSP (trigger, autocorrelação,
pitch harmônico, detecção de acordes e métricas) para economizar CPU em
notebooks mais modestos (ex.: Intel Core i3) mantendo a FFT rápida e fluida.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from src.metrics import AudioMetrics, compute_audio_metrics
from src.spectral import (
    ChordResult,
    HarmonicPitchResult,
    SpectrumResult,
    compute_oscilloscope_spectrum,
    estimate_chord_notes,
    estimate_harmonic_pitch,
)
from src.triggering import PeriodResult, TriggerResult, detect_signal_trigger, estimate_signal_period


@dataclass(frozen=True)
class AnalysisConfig:
    """Seleciona quais módulos DSP são executados sobre cada frame de áudio."""

    enable_waveform: bool = True
    enable_acf: bool = True
    enable_pitch: bool = True
    enable_chords: bool = False
    enable_metrics: bool = True


@dataclass(frozen=True)
class PerformanceProfile:
    """Preset de desempenho combinando tamanho FFT, FPS, módulos DSP e renderização."""

    key: str
    label: str
    fft_size: int
    fps: int
    show_waveform: bool
    enable_acf: bool
    enable_pitch_by_default: bool
    always_compute_pitch: bool
    enable_chords_by_default: bool
    show_peak_by_default: bool
    show_note_by_default: bool
    antialiasing: bool
    slow_divider: int
    chunk_size: int = 1024


PERFORMANCE_PROFILES: dict[str, PerformanceProfile] = {
    "smooth": PerformanceProfile(
        key="smooth",
        label="Fluido (60 FPS)",
        fft_size=4096,
        fps=60,
        show_waveform=True,
        enable_acf=True,
        enable_pitch_by_default=True,
        always_compute_pitch=True,
        enable_chords_by_default=False,
        show_peak_by_default=True,
        show_note_by_default=True,
        antialiasing=True,
        slow_divider=4,
        chunk_size=512,
    ),
    "turbo": PerformanceProfile(
        key="turbo",
        label="Turbo (120 FPS)",
        fft_size=4096,
        fps=120,
        show_waveform=True,
        enable_acf=True,
        enable_pitch_by_default=True,
        always_compute_pitch=True,
        enable_chords_by_default=False,
        show_peak_by_default=True,
        show_note_by_default=True,
        antialiasing=False,
        slow_divider=8,
        chunk_size=256,
    ),
    "full": PerformanceProfile(
        key="full",
        label="Completo (30 FPS)",
        fft_size=4096,
        fps=30,
        show_waveform=True,
        enable_acf=True,
        enable_pitch_by_default=True,
        always_compute_pitch=True,
        enable_chords_by_default=False,
        show_peak_by_default=True,
        show_note_by_default=True,
        antialiasing=True,
        slow_divider=2,
        chunk_size=1024,
    ),
    "lite": PerformanceProfile(
        key="lite",
        label="Leve (Laptop)",
        fft_size=2048,
        fps=20,
        show_waveform=True,
        enable_acf=False,
        enable_pitch_by_default=False,
        always_compute_pitch=False,
        enable_chords_by_default=False,
        show_peak_by_default=True,
        show_note_by_default=False,
        antialiasing=False,
        slow_divider=3,
        chunk_size=1024,
    ),
    "fft_only": PerformanceProfile(
        key="fft_only",
        label="Só FFT (Ultra Leve)",
        fft_size=2048,
        fps=20,
        show_waveform=False,
        enable_acf=False,
        enable_pitch_by_default=False,
        always_compute_pitch=False,
        enable_chords_by_default=False,
        show_peak_by_default=True,
        show_note_by_default=False,
        antialiasing=False,
        slow_divider=3,
        chunk_size=1024,
    ),
}

PROFILE_ORDER: tuple[str, ...] = ("smooth", "turbo", "full", "lite", "fft_only")


@dataclass
class FrameAnalysis:
    """Resultado modular de um frame analisado pelo pipeline."""

    samples: np.ndarray
    spectrum: SpectrumResult
    trigger: Optional[TriggerResult] = None
    period: Optional[PeriodResult] = None
    pitch: Optional[HarmonicPitchResult] = None
    chord: Optional[ChordResult] = None
    metrics: Optional[AudioMetrics] = None


def _build_aligned_waveform_only(
    samples: np.ndarray,
    sampling_frequency: float,
    trig: TriggerResult,
) -> PeriodResult:
    """Monta apenas os vetores alinhados pelo trigger sem executar autocorrelação FFT."""
    y_plot = samples[trig.trig_idx :] if samples.size > 0 else np.empty(0, dtype=np.float64)
    x_plot = np.arange(y_plot.size, dtype=np.float64)
    t_plot_ms = (x_plot / sampling_frequency) * 1e3 if sampling_frequency > 0 else x_plot
    return PeriodResult(
        period_samples=float("nan"),
        period_sec=float("nan"),
        freq_hz=float("nan"),
        is_periodic=False,
        method="skipped",
        x_plot=x_plot,
        t_plot_ms=t_plot_ms,
        y_plot=y_plot,
    )


def analyze_audio_frame(
    samples: np.ndarray,
    sampling_frequency: float,
    config: Optional[AnalysisConfig] = None,
) -> FrameAnalysis:
    """Executa apenas os estágios DSP habilitados em `config` sobre um bloco de áudio."""
    cfg = config or AnalysisConfig()
    arr = np.asarray(samples, dtype=np.float64).ravel()
    fs = float(sampling_frequency)

    spec = compute_oscilloscope_spectrum(arr, fs)

    trig: Optional[TriggerResult] = None
    per: Optional[PeriodResult] = None
    if cfg.enable_waveform:
        trig = detect_signal_trigger(arr)
        if cfg.enable_acf:
            per = estimate_signal_period(arr, fs, trig)
        else:
            per = _build_aligned_waveform_only(arr, fs, trig)

    pitch = estimate_harmonic_pitch(arr, fs) if cfg.enable_pitch else None
    chord = estimate_chord_notes(arr, fs) if cfg.enable_chords else None
    metrics = compute_audio_metrics(arr, fs) if cfg.enable_metrics else None

    return FrameAnalysis(
        samples=arr,
        spectrum=spec,
        trigger=trig,
        period=per,
        pitch=pitch,
        chord=chord,
        metrics=metrics,
    )
