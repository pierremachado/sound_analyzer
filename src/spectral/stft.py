"""STFT (Short-Time Fourier Transform) e buffer deslizante para espectrograma tempo-frequência.

Suporta dois modos complementares:
  1. `compute_stft_spectrogram`: STFT vetorizada sobre uma faixa completa de áudio/vídeo,
     com hop adaptativo para manter baixo uso de memória e alta responsividade mesmo em
     arquivos longos.
  2. `RollingStftBuffer`: histórico deslizante em tempo real (ring buffer) para captura ao
     vivo de microfone ou monitor do sistema.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class StftResult:
    """Resultado de um espectrograma STFT (magnitude unilateral em dBFS)."""

    times_sec: np.ndarray  # shape: (n_frames,)
    freq_axis: np.ndarray  # shape: (n_bins,)
    mag_dbfs: np.ndarray   # shape: (n_bins, n_frames), float32
    sample_rate: float
    n_fft: int
    hop_size: int

    @property
    def n_frames(self) -> int:
        return int(self.times_sec.size)

    @property
    def n_bins(self) -> int:
        return int(self.freq_axis.size)

    @property
    def duration_sec(self) -> float:
        if self.times_sec.size == 0:
            return 0.0
        return float(self.times_sec[-1])


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return arr[:, 0].astype(np.float32, copy=False)
        return np.mean(arr, axis=1, dtype=np.float32)
    return arr.ravel().astype(np.float32, copy=False)


def compute_stft_spectrogram(
    samples: np.ndarray,
    sampling_frequency: float,
    *,
    n_fft: int = 2048,
    hop_size: Optional[int] = None,
    max_frames: int = 1800,
) -> StftResult:
    """Calcula espectrograma STFT unilateral em dBFS com janela de Hann.

    Usa remoção de DC ponderada pela janela por quadro e normalização consistente com
    `compute_oscilloscope_spectrum` (0 dBFS = senoide de amplitude 1.0).
    """
    fs = float(sampling_frequency)
    mono = _to_mono_float32(samples)
    n_total = int(mono.size)
    n_win = max(64, int(n_fft))

    if n_total == 0 or fs <= 0.0:
        empty_1d = np.empty(0, dtype=np.float64)
        empty_2d = np.empty((0, 0), dtype=np.float32)
        return StftResult(
            times_sec=empty_1d,
            freq_axis=empty_1d,
            mag_dbfs=empty_2d,
            sample_rate=max(0.0, fs),
            n_fft=n_win,
            hop_size=max(1, n_win // 4),
        )

    # Garante pelo menos 1 janela completa (com zero-padding simétrico se sinal for mais curto)
    if n_total < n_win:
        padded = np.zeros(n_win, dtype=np.float32)
        padded[:n_total] = mono
        mono = padded
        n_total = n_win

    if hop_size is None:
        base_hop = max(64, n_win // 4)
        max_f = max(64, int(max_frames))
        span = max(1, n_total - n_win)
        adaptive_hop = int(np.ceil(span / max(1, max_f - 1)))
        hop = max(base_hop, adaptive_hop)
    else:
        hop = max(1, int(hop_size))

    n_frames = 1 + max(0, (n_total - n_win) // hop)
    starts = np.arange(n_frames, dtype=np.int64) * hop
    centers = starts + (n_win * 0.5)
    times_sec = centers / fs

    idx = np.arange(n_win, dtype=np.float32)
    win = (0.5 * (1.0 - np.cos(2.0 * np.pi * idx / max(1, n_win - 1)))).astype(np.float32)
    win_sum = float(np.sum(win))
    inv_win_sum = np.float32(1.0 / max(win_sum, 1e-12))

    n_bins = (n_win // 2) + 1
    freq_axis = np.fft.rfftfreq(n_win, d=1.0 / fs)
    mag_dbfs = np.empty((n_bins, n_frames), dtype=np.float32)

    last_paired = n_bins - (1 if (n_win % 2 == 0) else 0)
    offsets = np.arange(n_win, dtype=np.int64)

    # Processa em lotes para limitar pico de memória em faixas longas
    batch_size = 256
    for b0 in range(0, n_frames, batch_size):
        b1 = min(n_frames, b0 + batch_size)
        b_starts = starts[b0:b1]
        frames = mono[b_starts[:, None] + offsets[None, :]]  # (B, n_win)

        # Remoção de DC ponderada pela janela em cada quadro
        dc_weighted = (frames @ win) * inv_win_sum  # (B,)
        windowed = (frames - dc_weighted[:, None]) * win[None, :]

        spec = np.fft.rfft(windowed, axis=1)
        mag = (np.abs(spec).astype(np.float32)) * inv_win_sum
        if last_paired > 1:
            mag[:, 1:last_paired] *= np.float32(2.0)

        np.maximum(mag, np.float32(1e-6), out=mag)
        db = (np.float32(20.0) * np.log10(mag)).astype(np.float32, copy=False)
        mag_dbfs[:, b0:b1] = db.T

    return StftResult(
        times_sec=times_sec,
        freq_axis=freq_axis,
        mag_dbfs=mag_dbfs,
        sample_rate=fs,
        n_fft=n_win,
        hop_size=hop,
    )


class RollingStftBuffer:
    """Buffer circular de fatias FFT (dBFS) para espectrograma ao vivo no tempo."""

    def __init__(self, max_columns: int = 480) -> None:
        self.max_columns = max(16, int(max_columns))
        self._freq_axis: Optional[np.ndarray] = None
        self._sample_rate: float = 0.0
        self._n_fft: int = 0
        self._buf: Optional[np.ndarray] = None  # shape: (n_bins, max_columns)
        self._times: np.ndarray = np.zeros(self.max_columns, dtype=np.float64)
        self._write_pos = 0
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    @property
    def freq_axis(self) -> np.ndarray:
        if self._freq_axis is None:
            return np.empty(0, dtype=np.float64)
        return self._freq_axis

    def clear(self) -> None:
        self._write_pos = 0
        self._count = 0
        if self._buf is not None:
            self._buf.fill(np.float32(-120.0))
        self._times.fill(0.0)

    def push(
        self,
        freq_axis: np.ndarray,
        mag_dbfs: np.ndarray,
        timestamp_sec: float,
        *,
        sample_rate: float = 0.0,
        n_fft: int = 0,
    ) -> None:
        """Adiciona uma nova coluna espectral ao histórico temporal."""
        freqs = np.asarray(freq_axis, dtype=np.float64).ravel()
        mags = np.asarray(mag_dbfs, dtype=np.float32).ravel()
        if freqs.size == 0 or freqs.size != mags.size:
            return

        need_reset = (
            self._buf is None
            or self._freq_axis is None
            or self._freq_axis.size != freqs.size
            or (sample_rate > 0 and abs(sample_rate - self._sample_rate) > 1.0)
            or (n_fft > 0 and n_fft != self._n_fft)
        )
        if need_reset:
            self._freq_axis = freqs.copy()
            self._sample_rate = float(sample_rate)
            self._n_fft = int(n_fft)
            self._buf = np.full((freqs.size, self.max_columns), np.float32(-120.0), dtype=np.float32)
            self._times.fill(0.0)
            self._write_pos = 0
            self._count = 0

        assert self._buf is not None
        self._buf[:, self._write_pos] = mags
        self._times[self._write_pos] = float(timestamp_sec)
        self._write_pos = (self._write_pos + 1) % self.max_columns
        if self._count < self.max_columns:
            self._count += 1

    def get_snapshot(
        self,
        window_sec: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retorna `(times_rel_sec, freq_axis, mag_dbfs)` em ordem cronológica.

        `times_rel_sec` é relativo ao instante mais recente (`<= 0.0`, onde `0.0` é agora).
        """
        if self._buf is None or self._freq_axis is None or self._count == 0:
            empty1 = np.empty(0, dtype=np.float64)
            return empty1, empty1, np.empty((0, 0), dtype=np.float32)

        if self._count < self.max_columns:
            cols = self._buf[:, : self._count].copy()
            ts = self._times[: self._count].copy()
        else:
            p = self._write_pos
            cols = np.concatenate((self._buf[:, p:], self._buf[:, :p]), axis=1)
            ts = np.concatenate((self._times[p:], self._times[:p]))

        t_now = float(ts[-1])
        t_rel = ts - t_now  # [-T ... 0.0]

        if window_sec is not None and window_sec > 0.0 and t_rel.size > 1:
            keep = t_rel >= -float(window_sec)
            if np.count_nonzero(keep) >= 1:
                idx0 = max(0, int(np.argmax(keep)) - 1)
                t_rel = t_rel[idx0:]
                cols = cols[:, idx0:]

        return t_rel, self._freq_axis, cols
