"""Espectro unilateral de magnitude com janela de Hann em dBFS e detecção de pico.

Adaptado para sinais de áudio normalizados em [-1.0, +1.0] (0 dBFS = senoide de
amplitude 1.0), com remoção de DC ponderada pela janela e interpolação parabólica
sub-bin para estimativa precisa de pico de frequência.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np


@dataclass
class SpectrumResult:
    freq_axis: np.ndarray
    mag_lin: np.ndarray
    mag_dbfs: np.ndarray
    peak_frequency: float
    peak_bin_frequency: float
    peak_dbfs: float


@lru_cache(maxsize=16)
def _hann_window(n: int) -> tuple[np.ndarray, float]:
    """Retorna janela de Hann e sua soma em cache por tamanho de bloco."""
    if n > 2:
        idx = np.arange(n, dtype=np.float64)
        win = 0.5 * (1.0 - np.cos(2.0 * np.pi * idx / (n - 1)))
    else:
        win = np.ones(n, dtype=np.float64)
    return win, float(np.sum(win))


@lru_cache(maxsize=16)
def _rfft_freq_axis(n: int, fs: float) -> np.ndarray:
    """Retorna eixo de frequências unilateral em cache por (N, fs)."""
    return np.fft.rfftfreq(n, d=1.0 / fs)


def compute_oscilloscope_spectrum(
    samples: np.ndarray,
    sampling_frequency: float,
    *,
    detect_peak: bool = True,
) -> SpectrumResult:
    """Calcula FFT unilateral com janela de Hann, magnitude em dBFS e pico opcional."""
    arr = np.asarray(samples, dtype=np.float64).ravel()
    n = arr.size
    fs = float(sampling_frequency)

    if n == 0 or fs <= 0:
        empty = np.empty(0, dtype=np.float64)
        return SpectrumResult(
            freq_axis=empty,
            mag_lin=empty,
            mag_dbfs=empty,
            peak_frequency=float("nan"),
            peak_bin_frequency=float("nan"),
            peak_dbfs=float("nan"),
        )

    win, win_sum = _hann_window(n)
    # Remove DC ponderado pela janela para evitar vazamento artificial em 0 Hz
    dc_weighted = float(np.dot(arr, win) / win_sum) if win_sum > 1e-12 else float(np.mean(arr))
    s_ac = arr - dc_weighted
    y_fft = np.fft.rfft(s_ac * win)
    mag = np.abs(y_fft) / win_sum

    # DC (bin 0) e Nyquist (último bin quando N é par) não possuem par negativo.
    last_paired = mag.size - (1 if (n % 2 == 0) else 0)
    if last_paired > 1:
        mag[1:last_paired] *= 2.0

    freq_axis = _rfft_freq_axis(n, fs)
    mag_dbfs = 20.0 * np.log10(np.maximum(mag, 1e-6))

    peak_frequency = float("nan")
    peak_bin_frequency = float("nan")
    peak_dbfs = float("nan")

    if detect_peak and n > 1 and np.any(arr != arr[0]):
        k = 1 + int(np.argmax(mag[1:]))
        peak_bin_frequency = float(freq_axis[k])
        peak_frequency = peak_bin_frequency
        peak_dbfs = float(mag_dbfs[k])

        # Interpolação parabólica em dB para precisão sub-bin
        if 1 < k < mag.size - 1:
            alpha = float(mag_dbfs[k - 1])
            beta = float(mag_dbfs[k])
            gamma = float(mag_dbfs[k + 1])
            denom = alpha - 2.0 * beta + gamma
            if abs(denom) > 1e-12:
                delta = 0.5 * (alpha - gamma) / denom
                if -0.5 <= delta <= 0.5:
                    peak_frequency = (k + delta) * (fs / n)
                    peak_dbfs = beta - 0.25 * (alpha - gamma) * delta

    return SpectrumResult(
        freq_axis=freq_axis,
        mag_lin=mag,
        mag_dbfs=mag_dbfs,
        peak_frequency=peak_frequency,
        peak_bin_frequency=peak_bin_frequency,
        peak_dbfs=peak_dbfs,
    )
