"""Cálculo de telemetria básica de áudio (RMS, Pico, Vpp, DC Offset e Clipping)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class AudioMetrics:
    rms_lin: float
    rms_dbfs: float
    peak_lin: float
    peak_dbfs: float
    vpp: float
    dc_offset: float
    is_clipping: bool


def compute_audio_metrics(samples: np.ndarray) -> AudioMetrics:
    """Calcula métricas básicas de amplitude e clipping para áudio em [-1, +1]."""
    arr = np.asarray(samples, dtype=np.float64).ravel()

    if arr.size == 0:
        return AudioMetrics(
            rms_lin=0.0,
            rms_dbfs=-120.0,
            peak_lin=0.0,
            peak_dbfs=-120.0,
            vpp=0.0,
            dc_offset=0.0,
            is_clipping=False,
        )

    dc_offset = float(np.mean(arr))
    s_ac = arr - dc_offset

    rms_lin = float(np.sqrt(np.mean(s_ac * s_ac)))
    rms_dbfs = float(20.0 * np.log10(max(rms_lin, 1e-6)))

    peak_lin = float(np.max(np.abs(arr)))
    peak_dbfs = float(20.0 * np.log10(max(peak_lin, 1e-6)))

    vpp = float(np.max(arr) - np.min(arr))
    is_clipping = peak_lin >= 0.99

    return AudioMetrics(
        rms_lin=rms_lin,
        rms_dbfs=rms_dbfs,
        peak_lin=peak_lin,
        peak_dbfs=peak_dbfs,
        vpp=vpp,
        dc_offset=dc_offset,
        is_clipping=is_clipping,
    )
