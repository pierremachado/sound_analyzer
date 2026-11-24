"""Detecção polifônica opcional de notas individuais de acordes via análise espectral.

Usa extração iterativa por pente harmônico sobre grade MIDI com cancelamento
espectral suave no domínio de energia (inspirado em Klapuri) para separar
múltiplas notas simultâneas (ex.: C4 + E4 + G4 no piano/violão) evitando
falsos acordes causados por harmônicos de uma única nota ou fantasmas de
sub-oitava.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from src.metrics.audio_metrics import NOTE_NAMES, frequency_to_musical_note


_CHORD_TEMPLATES: tuple[tuple[frozenset[int], str, int], ...] = (
    # Tríades (3 classes de altura)
    (frozenset({0, 4, 7}), "", 1),
    (frozenset({0, 3, 7}), "m", 1),
    (frozenset({0, 3, 6}), "dim", 2),
    (frozenset({0, 4, 8}), "aug", 2),
    (frozenset({0, 2, 7}), "sus2", 3),
    (frozenset({0, 5, 7}), "sus4", 3),
    # Tétrades (4 classes de altura)
    (frozenset({0, 4, 7, 11}), "maj7", 1),
    (frozenset({0, 4, 7, 10}), "7", 1),
    (frozenset({0, 3, 7, 10}), "m7", 1),
    (frozenset({0, 3, 7, 11}), "m(maj7)", 2),
    (frozenset({0, 3, 6, 10}), "m7b5", 2),
    (frozenset({0, 3, 6, 9}), "dim7", 2),
    (frozenset({0, 4, 7, 9}), "6", 3),
    (frozenset({0, 3, 7, 9}), "m6", 3),
    (frozenset({0, 2, 4, 7}), "add9", 3),
    (frozenset({0, 2, 3, 7}), "m(add9)", 3),
    (frozenset({0, 5, 7, 10}), "7sus4", 3),
    # Acordes com nona (5 classes de altura)
    (frozenset({0, 2, 4, 7, 10}), "9", 2),
    (frozenset({0, 2, 4, 7, 11}), "maj9", 2),
    (frozenset({0, 2, 3, 7, 10}), "m9", 2),
    # Díade (power chord)
    (frozenset({0, 7}), "5", 4),
)


@dataclass
class DetectedNote:
    midi: int
    note_name: str
    pitch_class: str
    freq_hz: float
    cents: int
    strength: float
    peak_dbfs: float


@dataclass
class ChordResult:
    valid: bool
    notes: list[DetectedNote]
    notes_text: str
    chord_name: str
    formatted: str
    confidence: float


def _empty_chord_result() -> ChordResult:
    return ChordResult(
        valid=False,
        notes=[],
        notes_text="",
        chord_name="",
        formatted="",
        confidence=0.0,
    )


def identify_chord_name(midi_notes: list[int] | tuple[int, ...]) -> str:
    """Identifica o nome do acorde (incluindo inversões) a partir das notas MIDI ordenadas."""
    if not midi_notes:
        return ""

    ordered = sorted(set(int(m) for m in midi_notes))
    bass_pc = ordered[0] % 12
    pitch_classes = frozenset(m % 12 for m in ordered)

    if len(pitch_classes) < 2:
        return ""

    best_match: tuple[int, int, int, str] | None = None
    # Critério de ordenação (menor é melhor):
    # (não_é_baixo, prioridade_template, distancia_do_baixo, nome)
    for root in sorted(pitch_classes):
        intervals = frozenset((pc - root) % 12 for pc in pitch_classes)
        for tmpl_intervals, suffix, prio in _CHORD_TEMPLATES:
            if intervals == tmpl_intervals:
                root_name = NOTE_NAMES[root]
                is_inversion = 0 if root == bass_pc else 1
                if is_inversion:
                    name = f"{root_name}{suffix}/{NOTE_NAMES[bass_pc]}"
                else:
                    name = f"{root_name}{suffix}"
                cand = (is_inversion, prio, (root - bass_pc) % 12, name)
                if best_match is None or cand < best_match:
                    best_match = cand

    return best_match[3] if best_match is not None else ""


def estimate_chord_notes(
    samples: np.ndarray,
    sampling_frequency: float,
    a4_hz: float = 440.0,
    midi_min: int = 36,  # C2 (~65.4 Hz)
    midi_max: int = 96,  # C7 (~2093.0 Hz)
    max_notes: int = 6,
    max_harmonics: int = 8,
    min_peak_dbfs: float = -78.0,
    harmonic_decay: float = 0.78,
    min_note_ratio: float = 0.30,
) -> ChordResult:
    """Estima as notas musicais individuais presentes em um frame de áudio (acorde/polifonia).

    Etapas:
      1. Janela de Hann + FFT com zero-padding para resolver notas próximas.
      2. Extração de picos espectrais locais com interpolação parabólica em dB.
      3. Pontuação de candidatos MIDI sobre o espectro residual (exigindo presença
         da fundamental h=1 para evitar fantasmas de sub-oitava em quintas/acordes).
      4. Cancelamento iterativo no domínio de energia com envelope harmônico suave
         para remover harmônicos da nota extraída sem apagar harmônicos compartilhados
         de outras notas do acorde.
      5. Pós-filtragem de oitavas fantasmas e nomeação automática do acorde.
    """
    arr = np.asarray(samples, dtype=np.float64).ravel()
    n = arr.size
    fs = float(sampling_frequency)

    if n < 64 or fs <= 0.0 or not np.any(arr != arr[0]):
        return _empty_chord_result()

    f_nyq = fs * 0.5
    f_min_grid = a4_hz * (2.0 ** ((midi_min - 69) / 12.0))
    f_max_grid = min(a4_hz * (2.0 ** ((midi_max - 69) / 12.0)), f_nyq * 0.90)
    if f_max_grid <= f_min_grid:
        return _empty_chord_result()

    # Janela de Hann: melhor resolução de lóbulo principal para separar notas de acordes
    idx = np.arange(n, dtype=np.float64)
    win = 0.5 * (1.0 - np.cos((2.0 * np.pi * idx) / max(1, n - 1)))
    win_sum = float(np.sum(win))
    if win_sum <= 1e-12:
        return _empty_chord_result()

    s_ac = arr - float(np.dot(arr, win) / win_sum)
    if float(np.max(np.abs(s_ac))) < 1e-5:
        return _empty_chord_result()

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

    f_search_hi = min(f_nyq * 0.96, max(f_max_grid * 4.0, 10000.0))
    k_lo = max(1, int(math.floor((f_min_grid * 0.85) / df_zp)))
    k_hi = min(mag.size - 2, int(math.ceil(f_search_hi / df_zp)))
    if k_hi <= k_lo + 2:
        return _empty_chord_result()

    band_mag = mag[k_lo : k_hi + 1]
    max_mag = float(np.max(band_mag))
    max_dbfs = 20.0 * math.log10(max(max_mag, 1e-6))
    if max_dbfs < min_peak_dbfs:
        return _empty_chord_result()

    # Rejeita ruído de banda larga / branco
    k_noise_hi = min(k_hi, int(math.ceil(min(4500.0, f_search_hi) / df_zp)))
    noise_floor = float(np.median(mag[k_lo : max(k_lo + 1, k_noise_hi + 1)]))
    if noise_floor > 0.0 and (max_mag / noise_floor) < 4.0:
        return _empty_chord_result()

    # Limiar dinâmico (-36 dB abaixo do pico dominante e acima do piso de silêncio)
    peak_thresh = max(max_mag * 0.016, 10.0 ** (min_peak_dbfs / 20.0))
    mid = mag[k_lo : k_hi + 1]
    left = mag[k_lo - 1 : k_hi]
    right = mag[k_lo + 1 : k_hi + 2]
    local_idx = np.flatnonzero((mid > left) & (mid >= right) & (mid >= peak_thresh)) + k_lo
    if local_idx.size == 0:
        return _empty_chord_result()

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

    # Deduplica picos muito próximos mantendo os mais fortes
    order = np.argsort(raw_amps)[::-1]
    min_sep_hz = max(df_orig * 0.65, 3.5)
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
        if len(sel_freqs) >= 72:
            break

    peak_freqs = np.asarray(sel_freqs, dtype=np.float64)
    orig_amps = np.asarray(sel_amps, dtype=np.float64)
    peak_dbfs = np.asarray(sel_dbfs, dtype=np.float64)
    if peak_freqs.size == 0:
        return _empty_chord_result()

    total_peak_energy = float(np.sum(orig_amps * orig_amps))
    top_amp = float(orig_amps[0])
    min_f0_amp = max(top_amp * 0.08, peak_thresh)

    # Pré-computa tabela de notas MIDI candidatas na faixa [midi_min, midi_max]
    midi_grid = [
        m
        for m in range(int(midi_min), int(midi_max) + 1)
        if a4_hz * (2.0 ** ((m - 69) / 12.0)) <= f_max_grid
    ]
    if not midi_grid:
        return _empty_chord_result()

    weights_h = [harmonic_decay ** (h - 1) for h in range(1, max_harmonics + 1)]

    res_amps = orig_amps.copy()
    selected_midis: set[int] = set()
    extracted: list[tuple[int, float, float, float, float]] = []
    # (midi, freq_hz, raw_score, f0_dbfs, f0_res_amp)
    first_score = 0.0

    for _step in range(max(1, int(max_notes))):
        best_score = 0.0
        best_midi = -1
        best_f0_seed = float("nan")
        best_matches: dict[int, int] = {}
        best_f0_res_amp = 0.0

        for m in midi_grid:
            if m in selected_midis:
                continue

            f_nom = a4_hz * (2.0 ** ((m - 69) / 12.0))
            # Tolerância ~46 cents (metade de um semitom) para a fundamental
            tol_f0 = min(0.027 * f_nom, max(0.026 * f_nom, 0.55 * df_orig))
            # Evita cruzar o ponto médio para o semitom vizinho (~2.93% de f_nom)
            tol_f0 = min(tol_f0, 0.0285 * f_nom)

            diffs_1 = np.abs(peak_freqs - f_nom)
            idx_1 = int(np.argmin(diffs_1))
            err_1 = float(diffs_1[idx_1])
            amp_1 = float(res_amps[idx_1])

            # Exige fundamental real presente no residual (elimina sub-oitavas fantasmas)
            if err_1 > tol_f0 or amp_1 < min_f0_amp:
                continue

            f0_seed = float(peak_freqs[idx_1])
            q1 = math.cos(0.5 * math.pi * (err_1 / max(tol_f0, 1e-9)))
            score = weights_h[0] * math.sqrt(amp_1 / max(top_amp, 1e-12)) * (0.5 + 0.5 * q1 * q1)
            matches: dict[int, int] = {1: idx_1}
            used_peaks: set[int] = {idx_1}

            h_limit = min(max_harmonics, int(f_search_hi // f0_seed))
            for h in range(2, h_limit + 1):
                f_target = h * f0_seed
                tol_h = min(0.32 * f0_seed, max(0.022 * f_target, 0.50 * df_orig))
                diffs_h = np.abs(peak_freqs - f_target)
                idx_h = int(np.argmin(diffs_h))
                err_h = float(diffs_h[idx_h])
                amp_h = float(res_amps[idx_h])
                if err_h <= tol_h and idx_h not in used_peaks and amp_h > peak_thresh * 0.5:
                    qh = math.cos(0.5 * math.pi * (err_h / max(tol_h, 1e-9)))
                    score += weights_h[h - 1] * math.sqrt(amp_h / max(top_amp, 1e-12)) * (qh * qh)
                    matches[h] = idx_h
                    used_peaks.add(idx_h)

            if score > best_score:
                best_score = score
                best_midi = m
                best_f0_seed = f0_seed
                best_matches = matches
                best_f0_res_amp = amp_1

        if best_midi < 0 or best_score <= 0.0:
            break

        if first_score <= 0.0:
            first_score = best_score
        else:
            # Critério mais rigoroso para intervalos exatos de oitava/duodécima acima de
            # notas já extraídas, evitando harmônicos residuais virarem notas fantasmas.
            eff_ratio = min_note_ratio
            for prev_m, _, _, _, _ in extracted:
                diff_m = best_midi - prev_m
                if diff_m in (12, 19, 24):
                    eff_ratio = max(eff_ratio, 0.48)
                    break
            if best_score < first_score * eff_ratio:
                break

        # Refina f0 usando os primeiros harmônicos casados (h <= 4)
        num = 0.0
        den = 0.0
        for h, p_idx in best_matches.items():
            if h <= 4:
                w = float(res_amps[p_idx]) * min(float(h), 3.0)
                num += w * (float(peak_freqs[p_idx]) / h)
                den += w
        f0_refined = (num / den) if den > 1e-12 else best_f0_seed
        f0_dbfs = float(peak_dbfs[best_matches[1]])

        # Cancelamento espectral suave no domínio de energia (Klapuri-style):
        # remove a série harmônica esperada desta nota sem apagar energia excedente
        # de harmônicos compartilhados com outras notas do acorde (ex.: 3*C4 ≈ 2*G4).
        a_obs: dict[int, float] = {h: float(res_amps[p_idx]) for h, p_idx in best_matches.items()}
        a1 = a_obs.get(1, 0.0)
        h_max_matched = max(best_matches.keys())

        for h, p_idx in best_matches.items():
            cur_amp = a_obs[h]
            if h == 1:
                sub_amp = cur_amp
            else:
                a_prev = a_obs.get(h - 1, 0.0)
                a_next = a_obs.get(h + 1, 0.0) if h < h_max_matched else 0.0
                if a_prev > 0.0 and a_next > 0.0:
                    smooth_env = 0.5 * (a_prev + a_next) * 1.15
                elif a_prev > 0.0:
                    smooth_env = a_prev * 0.90
                else:
                    smooth_env = a1 * (0.82 ** (h - 1))
                decay_cap = a1 * (0.86 ** (h - 1))
                cap = max(smooth_env, decay_cap)
                sub_amp = min(cur_amp, cap)

            rem_sq = cur_amp * cur_amp - sub_amp * sub_amp
            res_amps[p_idx] = math.sqrt(rem_sq) if rem_sq > 1e-14 else 0.0

        selected_midis.add(best_midi)
        extracted.append((best_midi, f0_refined, best_score, f0_dbfs, best_f0_res_amp))

    if not extracted:
        return _empty_chord_result()

    # Confiança baseada na fração de energia explicada pelos picos cancelados
    rem_energy = float(np.sum(res_amps * res_amps))
    explained_ratio = max(0.0, min(1.0, (total_peak_energy - rem_energy) / max(total_peak_energy, 1e-12)))
    if explained_ratio < 0.25:
        return _empty_chord_result()

    # Converte para DetectedNote e ordena da nota mais grave para a mais aguda
    max_score = max(item[2] for item in extracted)
    detected_notes: list[DetectedNote] = []
    for midi_val, freq_hz, raw_score, db_val, _ in sorted(extracted, key=lambda x: x[0]):
        note_info = frequency_to_musical_note(freq_hz, a4_hz=a4_hz)
        if note_info.valid:
            note_name = note_info.note_name
            cents = note_info.cents
            midi_final = note_info.midi
        else:
            note_name = f"{NOTE_NAMES[midi_val % 12]}{(midi_val // 12) - 1}"
            cents = 0
            midi_final = midi_val
        pitch_class = NOTE_NAMES[midi_final % 12]
        detected_notes.append(
            DetectedNote(
                midi=midi_final,
                note_name=note_name,
                pitch_class=pitch_class,
                freq_hz=float(freq_hz),
                cents=int(cents),
                strength=float(raw_score / max(max_score, 1e-12)),
                peak_dbfs=float(db_val),
            )
        )

    # Deduplica caso o refinamento tenha mapeado duas entradas ao mesmo MIDI
    dedup: dict[int, DetectedNote] = {}
    for dn in detected_notes:
        if dn.midi not in dedup or dn.strength > dedup[dn.midi].strength:
            dedup[dn.midi] = dn
    final_notes = [dedup[k] for k in sorted(dedup.keys())]

    notes_text = " + ".join(dn.note_name for dn in final_notes)
    chord_name = identify_chord_name([dn.midi for dn in final_notes])
    formatted = f"{notes_text} ({chord_name})" if chord_name else notes_text

    return ChordResult(
        valid=True,
        notes=final_notes,
        notes_text=notes_text,
        chord_name=chord_name,
        formatted=formatted,
        confidence=explained_ratio,
    )
