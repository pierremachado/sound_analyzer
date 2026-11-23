"""Espectro unilateral de magnitude com janela de Hann em dBFS.

Portado e adaptado de `computeOscilloscopeSpectrum.m` (pbl2-pds/tools/octave)
para sinais de áudio normalizados em [-1.0, +1.0] (0 dBFS = senoide de amplitude 1.0),
com interpolação parabólica sub-bin para estimativa precisa de pico de frequência.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SpectrumResult:
    freq_axis: np.ndarray
    mag_lin: np.ndarray
    mag_dbfs: np.ndarray
    peak_frequency: float
    peak_bin_frequency: float
    peak_dbfs: float
    spectral_centroid_hz: float


def compute_oscilloscope_spectrum(
    samples: np.ndarray,
    sampling_frequency: float,
) -> SpectrumResult:
    """Calcula FFT unilateral com janela de Hann, magnitude em dBFS e pico refinado."""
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
            spectral_centroid_hz=float("nan"),
        )

    if n > 2:
        idx = np.arange(n, dtype=np.float64)
        win = 0.5 * (1.0 - np.cos(2.0 * np.pi * idx / (n - 1)))
    else:
        win = np.ones(n, dtype=np.float64)

    win_sum = float(np.sum(win))
    # Subtrai a média ponderada pela janela para remover DC real sem injetar
    # componente artificial em 0 Hz causada por ciclos incompletos na borda.
    dc_weighted = float(np.dot(arr, win) / win_sum) if win_sum > 1e-12 else float(np.mean(arr))
    s_ac = arr - dc_weighted
    y_fft = np.fft.rfft(s_ac * win)
    mag = np.abs(y_fft) / win_sum

    # DC (bin 0) e Nyquist (último bin quando N é par) não possuem par negativo.
    last_paired = mag.size - (1 if (n % 2 == 0) else 0)
    if last_paired > 1:
        mag[1:last_paired] *= 2.0

    freq_axis = np.fft.rfftfreq(n, d=1.0 / fs)
    mag_dbfs = 20.0 * np.log10(np.maximum(mag, 1e-6))

    peak_frequency = float("nan")
    peak_bin_frequency = float("nan")
    peak_dbfs = float("nan")
    spectral_centroid_hz = float("nan")

    if n > 1 and np.any(arr != arr[0]):
        k = 1 + int(np.argmax(mag[1:]))
        peak_bin_frequency = float(freq_axis[k])
        peak_frequency = peak_bin_frequency
        peak_dbfs = float(mag_dbfs[k])

        # Interpolação parabólica em dB para precisão sub-bin (~10x melhor)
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

        mag_sum = float(np.sum(mag[1:]))
        if mag_sum > 1e-12:
            spectral_centroid_hz = float(np.sum(freq_axis[1:] * mag[1:]) / mag_sum)

    return SpectrumResult(
        freq_axis=freq_axis,
        mag_lin=mag,
        mag_dbfs=mag_dbfs,
        peak_frequency=peak_frequency,
        peak_bin_frequency=peak_bin_frequency,
        peak_dbfs=peak_dbfs,
        spectral_centroid_hz=spectral_centroid_hz,
    )
