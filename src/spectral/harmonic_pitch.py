"""Estimativa de nota musical / frequência fundamental via análise de harmônicas (FFT).

Resolve o clássico problema de erro de oitava (ou harmônico dominante) em notas
graves de voz e instrumentos acústicos: mesmo quando a fundamental f0 é mais
fraca que o 2º, 3º ou 4º harmônico (ou até ausente pelo corte do microfone),
o algoritmo combina os picos espectrais em série harmônica (Subharmonic /
Harmonic Comb Matching) e refina f0 a partir dos harmônicos detectados.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class HarmonicPitchResult:
    fundamental_hz: float
    valid: bool
    confidence: float
    harmonic_count: int
    harmonic_numbers: np.ndarray
    harmonic_freqs: np.ndarray
    harmonic_dbfs: np.ndarray
    method: str  # "harmonic_comb" | "single_peak" | "silence" | "unpitched"


def _empty_pitch_result(method: str = "silence") -> HarmonicPitchResult:
    return HarmonicPitchResult(
        fundamental_hz=float("nan"),
        valid=False,
        confidence=0.0,
        harmonic_count=0,
        harmonic_numbers=np.empty(0, dtype=np.int32),
        harmonic_freqs=np.empty(0, dtype=np.float64),
        harmonic_dbfs=np.empty(0, dtype=np.float64),
        method=method,
    )


def estimate_harmonic_pitch(
    samples: np.ndarray,
    sampling_frequency: float,
    f_min: float = 40.0,
    f_max: float = 4200.0,
    max_harmonics: int = 10,
    min_peak_dbfs: float = -85.0,
    harmonic_decay: float = 0.80,
    min_confidence: float = 0.28,
) -> HarmonicPitchResult:
    """Estima a frequência fundamental (f0) de um frame de áudio usando suas harmônicas.

    Etapas:
      1. Remove DC e aplica janela de Blackman (lóbulos laterais <= -58 dB, evitando
         falsos picos espectrais) com zero-padding para alta resolução sub-bin.
      2. Extrai os picos locais significativos com interpolação parabólica em dB.
      3. Gera candidatos a fundamental f0 = f_pico / d (d = 1..8) e pontua cada
         candidato pela coerência harmônica ponderada (pesos decrescentes evitam
         erros de sub-oitava em senoides puras, enquanto a soma comprimida recupera
         f0 mesmo com fundamental fraca ou ausente).
      4. Refina f0 pela média ponderada de (f_h / h) nos harmônicos detectados.
    """
    arr = np.asarray(samples, dtype=np.float64).ravel()
    n = arr.size
    fs = float(sampling_frequency)

    if n < 32 or fs <= 0.0 or not np.any(arr != arr[0]):
        return _empty_pitch_result("silence")

    f_nyq = fs * 0.5
    f_lo = max(20.0, float(f_min))
    f_hi = min(float(f_max), f_nyq * 0.95)
    if f_hi <= f_lo:
        return _empty_pitch_result("silence")

    # Janela de Blackman: lóbulos laterais em -58 dB impedem que vazamento
    # espectral de um pico forte seja confundido com harmônicos reais.
    idx = np.arange(n, dtype=np.float64)
    phase = (2.0 * np.pi * idx) / max(1, n - 1)
    win = 0.42 - 0.50 * np.cos(phase) + 0.08 * np.cos(2.0 * phase)
    win_sum = float(np.sum(win))
    if win_sum <= 1e-12:
        return _empty_pitch_result("silence")

    s_ac = arr - float(np.dot(arr, win) / win_sum)
    if float(np.max(np.abs(s_ac))) < 1e-5:
        return _empty_pitch_result("silence")

    # Zero-padding para interpolação suave do espectro (~1.3 a 2.7 Hz/bin em 44.1 kHz)
    min_pow2 = 1 << (n - 1).bit_length()
    target_zp = min(32768, max(16384, 1 << (n * 4 - 1).bit_length()))
    n_fft = max(min_pow2, target_zp)

    spec = np.fft.rfft(s_ac * win, n=n_fft)
    mag = np.abs(spec) / win_sum
    last_paired = mag.size - (1 if (n_fft % 2 == 0) else 0)
    if last_paired > 1:
        mag[1:last_paired] *= 2.0

    mag_dbfs = 20.0 * np.log10(np.maximum(mag, 1e-6))
    df_zp = fs / n_fft
    df_orig = fs / n

    f_search_hi = min(f_nyq * 0.98, max(f_hi, 12000.0))
    k_lo = max(1, int(math.floor((f_lo * 0.85) / df_zp)))
    k_hi = min(mag.size - 2, int(math.ceil(f_search_hi / df_zp)))
    if k_hi <= k_lo + 2:
        return _empty_pitch_result("silence")

    band_mag = mag[k_lo : k_hi + 1]
    max_mag = float(np.max(band_mag))
    max_dbfs = 20.0 * math.log10(max(max_mag, 1e-6))
    if max_dbfs < min_peak_dbfs:
        return _empty_pitch_result("silence")

    # Rejeita ruído branco puro verificando proeminência do pico sobre a mediana espectral
    k_noise_hi = min(k_hi, int(math.ceil(min(4500.0, f_search_hi) / df_zp)))
    noise_floor = float(np.median(mag[k_lo : max(k_lo + 1, k_noise_hi + 1)]))
    if noise_floor > 0.0 and (max_mag / noise_floor) < 3.8:
        return _empty_pitch_result("unpitched")

    # Limiar dinâmico: -40 dB abaixo do pico dominante e acima do piso de silêncio
    peak_thresh = max(max_mag * 0.01, 10.0 ** (min_peak_dbfs / 20.0))

    # Localiza todos os máximos locais acima do limiar
    mid = mag[k_lo : k_hi + 1]
    left = mag[k_lo - 1 : k_hi]
    right = mag[k_lo + 1 : k_hi + 2]
    local_idx = np.flatnonzero((mid > left) & (mid >= right) & (mid >= peak_thresh)) + k_lo

    if local_idx.size == 0:
        return _empty_pitch_result("unpitched")

    # Refinamento parabólico em dB de cada pico local
    raw_freqs: list[float] = []
    raw_amps: list[float] = []
    raw_dbfs: list[float] = []
    for k in local_idx.tolist():
        alpha = float(mag_dbfs[k - 1])
        beta = float(mag_dbfs[k])
        gamma = float(mag_dbfs[k + 1])
        denom = alpha - 2.0 * beta + gamma
        delta = 0.0
        if abs(denom) > 1e-12:
            d_est = 0.5 * (alpha - gamma) / denom
            if -0.5 <= d_est <= 0.5:
                delta = d_est
        f_pk = (k + delta) * df_zp
        db_pk = beta - 0.25 * (alpha - gamma) * delta
        amp_pk = 10.0 ** (db_pk / 20.0)
        raw_freqs.append(f_pk)
        raw_amps.append(amp_pk)
        raw_dbfs.append(db_pk)

    # Ordena por amplitude decrescente e filtra duplicatas muito próximas
    order = np.argsort(raw_amps)[::-1]
    min_sep_hz = max(df_orig * 0.75, 4.0)
    sel_freqs: list[float] = []
    sel_amps: list[float] = []
    sel_dbfs: list[float] = []

    for i in order.tolist():
        f_i = raw_freqs[i]
        if any(abs(f_i - f_kept) < min_sep_hz for f_kept in sel_freqs):
            continue
        sel_freqs.append(f_i)
        sel_amps.append(raw_amps[i])
        sel_dbfs.append(raw_dbfs[i])
        if len(sel_freqs) >= 40:
            break

    peak_freqs = np.asarray(sel_freqs, dtype=np.float64)
    peak_amps = np.asarray(sel_amps, dtype=np.float64)
    peak_dbfs = np.asarray(sel_dbfs, dtype=np.float64)

    if peak_freqs.size == 0:
        return _empty_pitch_result("unpitched")

    top_amp = float(peak_amps[0])
    # Compressão por raiz quadrada dá peso adequado a harmônicos presentes sem
    # deixar um único pico de formante esmagar o restante da série harmônica.
    amp_compressed = np.sqrt(np.maximum(peak_amps / max(top_amp, 1e-12), 0.0))
    total_peak_energy = float(np.sum(peak_amps * peak_amps))

    # Gera candidatos f0 = f_pico / d a partir dos picos mais fortes
    raw_candidates: list[float] = []
    n_seed = min(peak_freqs.size, 14)
    for idx_p in range(n_seed):
        fp = float(peak_freqs[idx_p])
        for div in range(1, 9):
            cand = fp / div
            if f_lo <= cand <= f_hi:
                raw_candidates.append(cand)

    if not raw_candidates:
        # Nenhum candidato dentro da faixa musical [f_lo, f_hi]
        return _empty_pitch_result("unpitched")

    # Deduplica candidatos muito próximos (< 0.4%) para performance
    raw_candidates.sort()
    candidates: list[float] = [raw_candidates[0]]
    for c in raw_candidates[1:]:
        if (c - candidates[-1]) > 0.004 * candidates[-1]:
            candidates.append(c)

    # Pré-calcula pesos decrescentes w_h = decay^(h - 1)
    weights_h = [harmonic_decay ** (h - 1) for h in range(1, max_harmonics + 1)]

    best_score = -1.0
    best_f0 = float("nan")
    best_matches: list[tuple[int, int]] = []  # (harmonic_number, peak_index)

    for f0 in candidates:
        h_limit = min(max_harmonics, int(f_search_hi // f0))
        if h_limit < 1:
            continue

        score = 0.0
        used_peaks: set[int] = set()
        matches: list[tuple[int, int]] = []

        for h in range(1, h_limit + 1):
            f_target = h * f0
            tol = min(0.35 * f0, max(0.028 * f_target, 0.45 * df_orig))
            diffs = np.abs(peak_freqs - f_target)
            idx_min = int(np.argmin(diffs))
            err = float(diffs[idx_min])
            if err <= tol and idx_min not in used_peaks:
                # Qualidade do encaixe em cosseno quadrado (favorece alinhamento exato)
                q = math.cos(0.5 * math.pi * (err / max(tol, 1e-9)))
                q_sq = q * q
                score += weights_h[h - 1] * float(amp_compressed[idx_min]) * q_sq
                used_peaks.add(idx_min)
                matches.append((h, idx_min))

        if score > best_score:
            best_score = score
            best_f0 = f0
            best_matches = matches

    if not math.isfinite(best_f0) or not best_matches:
        return _empty_pitch_result("unpitched")

    # Refina f0 usando todos os harmônicos casados (priorizando h <= 6 para evitar
    # eventual inarmonicidade em parciais muito agudos de cordas tensas).
    low_matches = [m for m in best_matches if m[0] <= 6] or best_matches
    num = 0.0
    den = 0.0
    for h, p_idx in low_matches:
        w = float(peak_amps[p_idx]) * min(float(h), 4.0)
        num += w * (float(peak_freqs[p_idx]) / h)
        den += w

    f0_refined = (num / den) if den > 1e-12 else best_f0

    matched_nums = np.asarray([h for h, _ in best_matches], dtype=np.int32)
    matched_freqs = np.asarray([peak_freqs[p_idx] for _, p_idx in best_matches], dtype=np.float64)
    matched_dbfs = np.asarray([peak_dbfs[p_idx] for _, p_idx in best_matches], dtype=np.float64)
    matched_amps = np.asarray([peak_amps[p_idx] for _, p_idx in best_matches], dtype=np.float64)

    matched_energy = float(np.sum(matched_amps * matched_amps))
    confidence = min(1.0, max(0.0, matched_energy / max(total_peak_energy, 1e-12)))
    if confidence < min_confidence:
        return _empty_pitch_result("unpitched")
    method = "harmonic_comb" if len(best_matches) >= 2 else "single_peak"

    return HarmonicPitchResult(
        fundamental_hz=float(f0_refined),
        valid=True,
        confidence=confidence,
        harmonic_count=len(best_matches),
        harmonic_numbers=matched_nums,
        harmonic_freqs=matched_freqs,
        harmonic_dbfs=matched_dbfs,
        method=method,
    )
