"""Cálculo de métricas de áudio (RMS, Pico, Crest Factor, ZCR, Clipping) e nota musical."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass
class AudioMetrics:
    rms_lin: float
    rms_dbfs: float
    peak_lin: float
    peak_dbfs: float
    vpp: float
    dc_offset: float
    crest_factor_db: float
    is_clipping: bool
    zcr_hz: float


@dataclass
class NoteInfo:
    valid: bool
    note_name: str
    midi: int
    cents: int
    exact_freq_hz: float
    formatted: str


def compute_audio_metrics(samples: np.ndarray, sampling_frequency: float) -> AudioMetrics:
    """Calcula métricas de amplitude, dinâmica e taxa de cruzamento por zero."""
    arr = np.asarray(samples, dtype=np.float64).ravel()
    fs = float(sampling_frequency)

    if arr.size == 0:
        return AudioMetrics(
            rms_lin=0.0,
            rms_dbfs=-120.0,
            peak_lin=0.0,
            peak_dbfs=-120.0,
            vpp=0.0,
            dc_offset=0.0,
            crest_factor_db=0.0,
            is_clipping=False,
            zcr_hz=0.0,
        )

    dc_offset = float(np.mean(arr))
    s_ac = arr - dc_offset

    rms_lin = float(np.sqrt(np.mean(s_ac * s_ac)))
    rms_dbfs = float(20.0 * np.log10(max(rms_lin, 1e-6)))

    peak_lin = float(np.max(np.abs(arr)))
    peak_dbfs = float(20.0 * np.log10(max(peak_lin, 1e-6)))

    vpp = float(np.max(arr) - np.min(arr))
    crest_factor_db = (peak_dbfs - rms_dbfs) if rms_lin > 1e-6 else 0.0
    is_clipping = peak_lin >= 0.99

    if arr.size > 1 and fs > 0 and rms_lin > 1e-5:
        signs = s_ac >= 0.0
        crossings = int(np.count_nonzero(signs[1:] != signs[:-1]))
        # 2 cruzamentos por ciclo completo -> taxa de cruzamento em Hz (ciclos/s)
        duration_sec = (arr.size - 1) / fs
        zcr_hz = (crossings / 2.0) / duration_sec if duration_sec > 0 else 0.0
    else:
        zcr_hz = 0.0

    return AudioMetrics(
        rms_lin=rms_lin,
        rms_dbfs=rms_dbfs,
        peak_lin=peak_lin,
        peak_dbfs=peak_dbfs,
        vpp=vpp,
        dc_offset=dc_offset,
        crest_factor_db=crest_factor_db,
        is_clipping=is_clipping,
        zcr_hz=zcr_hz,
    )


def frequency_to_musical_note(freq_hz: float, a4_hz: float = 440.0) -> NoteInfo:
    """Converte uma frequência (Hz) na nota musical mais próxima (afinação A4 = 440 Hz)."""
    if not math.isfinite(freq_hz) or freq_hz < 16.0 or freq_hz > 16000.0:
        return NoteInfo(
            valid=False,
            note_name="---",
            midi=-1,
            cents=0,
            exact_freq_hz=float("nan"),
            formatted="---",
        )

    midi_float = 69.0 + 12.0 * math.log2(freq_hz / a4_hz)
    midi_round = int(round(midi_float))
    cents = int(round((midi_float - midi_round) * 100.0))

    # Ajusta borda +/- 50 cents
    if cents == 50:
        cents = -50
        midi_round += 1

    note_idx = midi_round % 12
    octave = (midi_round // 12) - 1
    note_name = f"{NOTE_NAMES[note_idx]}{octave}"
    exact_freq = a4_hz * (2.0 ** ((midi_round - 69) / 12.0))
    formatted = f"{note_name} ({cents:+d} cents)"

    return NoteInfo(
        valid=True,
        note_name=note_name,
        midi=midi_round,
        cents=cents,
        exact_freq_hz=exact_freq,
        formatted=formatted,
    )
