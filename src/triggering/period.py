"""Estimativa robusta de período e frequência fundamental para sinais de áudio.

Portado e adaptado de `estimateSignalPeriod.m` (pbl2-pds/tools/octave),
substituindo o modelo triangular 8-bit por autocorrelação normalizada via FFT
com fallback para intervalos de cruzamento por zero.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .trigger import SILENCE_VPP_THRESHOLD, TriggerResult


@dataclass
class PeriodResult:
    period_samples: float
    period_sec: float
    freq_hz: float
    is_periodic: bool
    method: str
    x_plot: np.ndarray
    t_plot_ms: np.ndarray
    y_plot: np.ndarray


def _estimate_period_autocorr(
    samples: np.ndarray,
    fs: float,
    f_min: float = 40.0,
    f_max: float = 4000.0,
    min_corr: float = 0.30,
) -> float:
    """Estima o período fundamental em amostras via autocorrelação normalizada."""
    n = samples.size
    if n < 32 or fs <= 0:
        return float("nan")

    s_ac = samples - float(np.mean(samples))
    energy = float(np.dot(s_ac, s_ac))
    if energy <= 1e-12:
        return float("nan")

    # Autocorrelação rápida via FFT com zero-padding linear
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(s_ac, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n]
    if acf[0] <= 1e-12:
        return float("nan")
    acf = acf / acf[0]

    lag_min = max(2, int(np.floor(fs / f_max)))
    lag_max = min(n // 2, int(np.ceil(fs / f_min)))
    if lag_max <= lag_min + 2:
        return float("nan")

    # Aguarda o primeiro cruzamento abaixo de zero (ou primeiro mínimo local)
    # para não travar no lóbulo principal em lag = 0.
    neg_idx = np.flatnonzero(acf[1:lag_max] <= 0.0)
    if neg_idx.size > 0:
        search_start = max(lag_min, int(neg_idx[0]) + 1)
    else:
        d_acf = np.diff(acf[:lag_max])
        rise_idx = np.flatnonzero(d_acf > 0.0)
        if rise_idx.size == 0:
            return float("nan")
        search_start = max(lag_min, int(rise_idx[0]) + 1)

    if search_start >= lag_max - 1:
        return float("nan")

    region = acf[search_start : lag_max + 1]
    if region.size < 3:
        return float("nan")

    # Localiza todos os máximos locais acima do limiar de confiança
    local_max_rel = np.flatnonzero(
        (region[1:-1] > region[:-2])
        & (region[1:-1] >= region[2:])
        & (region[1:-1] >= min_corr)
    ) + 1

    if local_max_rel.size == 0:
        return float("nan")

    peak_vals = region[local_max_rel]
    best_val = float(np.max(peak_vals))

    # Heurística anti-oitava: escolhe o primeiro pico dentro de 85% do máximo global
    strong_peaks = local_max_rel[peak_vals >= 0.85 * best_val]
    chosen_lag = search_start + int(strong_peaks[0])

    # Refinamento parabólico de 3 pontos ao redor do pico de autocorrelação
    if 1 <= chosen_lag < n - 1:
        y_m1 = float(acf[chosen_lag - 1])
        y_0 = float(acf[chosen_lag])
        y_p1 = float(acf[chosen_lag + 1])
        denom = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom) > 1e-12:
            delta = 0.5 * (y_m1 - y_p1) / denom
            delta = max(-0.5, min(0.5, delta))
            return float(chosen_lag) + delta

    return float(chosen_lag)


def estimate_signal_period(
    samples: np.ndarray,
    sampling_frequency: float,
    trig: TriggerResult,
) -> PeriodResult:
    """Estima período, frequência fundamental e vetores alinhados pelo trigger."""
    arr = np.asarray(samples, dtype=np.float64).ravel()
    fs = float(sampling_frequency)

    y_plot = arr[trig.trig_idx :] if arr.size > 0 else np.empty(0, dtype=np.float64)
    x_plot = np.arange(y_plot.size, dtype=np.float64)
    t_plot_ms = (x_plot / fs) * 1e3 if fs > 0 else x_plot

    if arr.size < 16 or fs <= 0 or trig.s_vpp < SILENCE_VPP_THRESHOLD:
        return PeriodResult(
            period_samples=float("nan"),
            period_sec=float("nan"),
            freq_hz=float("nan"),
            is_periodic=False,
            method="silence",
            x_plot=x_plot,
            t_plot_ms=t_plot_ms,
            y_plot=y_plot,
        )

    period_samples = _estimate_period_autocorr(arr, fs)
    method = "autocorr"

    # Fallback para mediana dos intervalos de cruzamento por zero
    if not np.isfinite(period_samples):
        periods_est: list[np.ndarray] = []
        if trig.rising_crossings.size >= 2:
            periods_est.append(np.diff(trig.rising_crossings))
        if trig.falling_crossings.size >= 2:
            periods_est.append(np.diff(trig.falling_crossings))

        if periods_est:
            all_p = np.concatenate(periods_est)
            valid_p = all_p[all_p > 1.0]
            if valid_p.size > 0:
                period_samples = float(np.median(valid_p))
                method = "zero_crossing"

    if np.isfinite(period_samples) and period_samples > 0:
        period_sec = period_samples / fs
        freq_hz = fs / period_samples
        is_periodic = True
    else:
        period_samples = float("nan")
        period_sec = float("nan")
        freq_hz = float("nan")
        is_periodic = False
        method = "none"

    return PeriodResult(
        period_samples=period_samples,
        period_sec=period_sec,
        freq_hz=freq_hz,
        is_periodic=is_periodic,
        method=method,
        x_plot=x_plot,
        t_plot_ms=t_plot_ms,
        y_plot=y_plot,
    )
