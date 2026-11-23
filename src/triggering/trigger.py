"""Detecção automática de extremos e trigger com histerese para áudio normalizado [-1, 1].

Portado e adaptado de `detectSignalTrigger.m` (pbl2-pds/tools/octave).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


SILENCE_VPP_THRESHOLD = 0.008  # ~ -48 dBFS pico


@dataclass
class TriggerResult:
    s_min: float
    s_max: float
    s_vpp: float
    s_mean: float
    trig_level: float
    hyst: float
    rising_crossings: np.ndarray
    falling_crossings: np.ndarray
    trig_idx: int
    trig_str: str


def detect_signal_trigger(samples: np.ndarray) -> TriggerResult:
    """Detecta nível de trigger automático com histerese e cruzamentos sub-amostra.

    Para áudio normalizado em [-1, 1], utiliza o nível médio (próximo de zero)
    como referência de cruzamento e aplica histerese proporcional à excursão Vpp.
    """
    arr = np.asarray(samples, dtype=np.float64).ravel()
    sample_amount = arr.size

    if sample_amount == 0:
        return TriggerResult(
            s_min=0.0,
            s_max=0.0,
            s_vpp=0.0,
            s_mean=0.0,
            trig_level=0.0,
            hyst=0.01,
            rising_crossings=np.empty(0, dtype=np.float64),
            falling_crossings=np.empty(0, dtype=np.float64),
            trig_idx=0,
            trig_str="AUTO (Sem dados)",
        )

    s_min = float(np.min(arr))
    s_max = float(np.max(arr))
    s_vpp = s_max - s_min
    s_mean = float(np.mean(arr))

    if s_vpp >= SILENCE_VPP_THRESHOLD:
        trig_level = s_mean
        hyst = max(0.003, 0.08 * s_vpp)
    else:
        return TriggerResult(
            s_min=s_min,
            s_max=s_max,
            s_vpp=s_vpp,
            s_mean=s_mean,
            trig_level=0.0,
            hyst=0.01,
            rising_crossings=np.empty(0, dtype=np.float64),
            falling_crossings=np.empty(0, dtype=np.float64),
            trig_idx=0,
            trig_str="AUTO (Silêncio / Livre)",
        )

    lookback = min(256, max(32, sample_amount // 16))

    # Pré-seleção vetorizada dos índices candidatos (muito mais rápido em tempo real)
    cand_rise = np.flatnonzero((arr[:-1] < trig_level) & (arr[1:] >= trig_level)) + 1
    cand_fall = np.flatnonzero((arr[:-1] > trig_level) & (arr[1:] <= trig_level)) + 1

    # Mescla ordenadamente candidatos de subida (+1) e descida (-1)
    if cand_rise.size == 0 and cand_fall.size == 0:
        rising = np.empty(0, dtype=np.float64)
        falling = np.empty(0, dtype=np.float64)
    else:
        indices = np.concatenate((cand_rise, cand_fall))
        kinds = np.concatenate((
            np.ones(cand_rise.size, dtype=np.int8),
            -np.ones(cand_fall.size, dtype=np.int8),
        ))
        order = np.argsort(indices, kind="mergesort")
        indices = indices[order]
        kinds = kinds[order]

        state = 0
        if arr[0] < (trig_level - hyst):
            state = -1
        elif arr[0] > (trig_level + hyst):
            state = 1

        rising_list: list[float] = []
        falling_list: list[float] = []

        low_thresh = trig_level - hyst
        high_thresh = trig_level + hyst

        for k, kind in zip(indices.tolist(), kinds.tolist()):
            start = max(0, k - lookback)
            if kind == 1 and state <= 0:
                if np.any(arr[start:k] < low_thresh):
                    denom = max(1e-12, float(arr[k] - arr[k - 1]))
                    frac = (trig_level - float(arr[k - 1])) / denom
                    rising_list.append((k - 1) + frac)
                    state = 1
            elif kind == -1 and state >= 0:
                if np.any(arr[start:k] > high_thresh):
                    denom = max(1e-12, float(arr[k - 1] - arr[k]))
                    frac = (float(arr[k - 1]) - trig_level) / denom
                    falling_list.append((k - 1) + frac)
                    state = -1

        rising = np.asarray(rising_list, dtype=np.float64)
        falling = np.asarray(falling_list, dtype=np.float64)

    if rising.size > 0:
        # Prefere o primeiro cruzamento na primeira metade do buffer para manter
        # janela ampla visível no osciloscópio.
        first_half = rising[rising <= (sample_amount * 0.5)]
        chosen = float(first_half[0]) if first_half.size > 0 else float(rising[0])
        trig_idx = max(0, min(sample_amount - 1, int(round(chosen))))
        trig_str = "AUTO (Travado)"
    else:
        trig_idx = 0
        trig_str = "AUTO (Livre)"

    return TriggerResult(
        s_min=s_min,
        s_max=s_max,
        s_vpp=s_vpp,
        s_mean=s_mean,
        trig_level=trig_level,
        hyst=hyst,
        rising_crossings=rising,
        falling_crossings=falling,
        trig_idx=trig_idx,
        trig_str=trig_str,
    )
