#!/usr/bin/env python3
"""Testes automatizados do Sound Analyzer (DSP, métricas, acordes, salvamento e GUI offscreen).

Portado e expandido de `testOscilloscope.m` (pbl2-pds/tools/octave/tests).
Execute na raiz do projeto:
  QT_QPA_PLATFORM=offscreen python3 tests/test_oscilloscope.py
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import wave
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sound_capture import save_audio_capture
from src.analysis import PERFORMANCE_PROFILES, AnalysisConfig, analyze_audio_frame
from src.audio import (
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    AudioFilePlayer,
    load_audio_file,
)
from src.metrics import compute_audio_metrics, frequency_to_musical_note
from src.spectral import (
    RollingStftBuffer,
    compute_oscilloscope_spectrum,
    compute_stft_spectrogram,
    estimate_chord_notes,
    estimate_harmonic_pitch,
    identify_chord_name,
)
from src.triggering import detect_signal_trigger, estimate_signal_period


def test_trigger_and_period_sine_440hz() -> None:
    fs = 44100.0
    n = 4096
    t = np.arange(n, dtype=np.float64) / fs
    f_true = 440.0
    samples = 0.8 * np.sin(2.0 * np.pi * f_true * t + 0.7)

    trig = detect_signal_trigger(samples)
    assert trig.trig_str == "AUTO (Travado)"
    assert trig.rising_crossings.size >= 35
    assert trig.trig_idx <= n // 2

    per = estimate_signal_period(samples, fs, trig)
    assert per.is_periodic
    assert abs(per.freq_hz - f_true) < 0.5, f"Esperado ~440 Hz, obtido {per.freq_hz}"


def test_period_complex_harmonic_tone() -> None:
    """Fundamental com harmônicos fortes (como violão/voz) não deve sofrer erro de oitava."""
    fs = 44100.0
    n = 8192
    t = np.arange(n, dtype=np.float64) / fs
    f0 = 220.0  # A3
    samples = (
        0.45 * np.sin(2.0 * np.pi * f0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 2 * f0 * t + 0.4)
        + 0.15 * np.sin(2.0 * np.pi * 3 * f0 * t + 1.1)
    )

    trig = detect_signal_trigger(samples)
    per = estimate_signal_period(samples, fs, trig)
    assert per.is_periodic
    assert abs(per.freq_hz - f0) < 0.5, f"Esperado ~220 Hz, obtido {per.freq_hz}"


def test_spectrum_scaling_and_parabolic_peak() -> None:
    fs = 8192.0
    n = 4096
    idx = np.arange(n, dtype=np.float64)

    # Nyquist com amplitude 1.0 (escala cheia) deve atingir 0 dBFS exato
    nyq = (-1.0) ** idx
    spec_nyq = compute_oscilloscope_spectrum(nyq, fs)
    assert abs(spec_nyq.mag_dbfs[-1]) < 1e-9, f"Nyquist dBFS={spec_nyq.mag_dbfs[-1]}"

    # Senoide exata em bin (128 Hz = bin 64) com amplitude 1.0 -> 0 dBFS
    sine_bin = np.sin(2.0 * np.pi * 64.0 * idx / n)
    spec_bin = compute_oscilloscope_spectrum(sine_bin, fs)
    assert abs(spec_bin.peak_dbfs) < 0.01
    assert abs(spec_bin.peak_frequency - 128.0) < 0.05

    # Senoide fora de bin (entre bins) deve ser refinada pela interpolação parabólica
    # e não deve gerar pico artificial em 0 Hz (remoção de DC ponderada pela janela)
    fs_audio = 44100.0
    t = np.arange(4096, dtype=np.float64) / fs_audio
    f_offbin = 440.0  # bin = 40.868 (não inteiro!)
    spec_off = compute_oscilloscope_spectrum(0.5 * np.sin(2.0 * np.pi * f_offbin * t), fs_audio)
    assert abs(spec_off.peak_frequency - f_offbin) < 0.35, (
        f"Interpolação parabólica imprecisa: {spec_off.peak_frequency}"
    )
    assert spec_off.mag_dbfs[0] <= -115.0, f"Vazamento artificial em 0 Hz: {spec_off.mag_dbfs[0]} dBFS"

    # Comprimento ímpar: último bin ainda possui par negativo
    n_odd = 4095
    idx_odd = np.arange(n_odd, dtype=np.float64)
    spec_odd = compute_oscilloscope_spectrum(np.cos(2.0 * np.pi * 100.0 * idx_odd / n_odd), fs)
    assert abs(spec_odd.peak_dbfs) < 0.01

    # Sinais constantes (sem componente AC) -> peak NaN
    for level in (-1.0, 0.0, 0.5, 1.0):
        spec_dc = compute_oscilloscope_spectrum(np.full(n, level), fs)
        assert math.isnan(spec_dc.peak_frequency)
        assert math.isnan(spec_dc.peak_dbfs)


def test_audio_metrics_and_musical_notes() -> None:
    fs = 44100.0
    t = np.arange(11025, dtype=np.float64) / fs  # 0.25 s -> resolução ZCR ~2 Hz
    sine = np.sin(2.0 * np.pi * 440.0 * t)
    metrics = compute_audio_metrics(sine, fs)

    # Senoide cheia: peak = 0 dBFS, RMS = -3.01 dBFS, Crest Factor = 3.01 dB
    assert abs(metrics.peak_dbfs - 0.0) < 0.01
    assert abs(metrics.rms_dbfs - (-3.0103)) < 0.05
    assert abs(metrics.crest_factor_db - 3.0103) < 0.05
    assert metrics.is_clipping is True
    assert abs(metrics.zcr_hz - 440.0) < 3.0, f"ZCR={metrics.zcr_hz}"

    # Notas musicais padrão
    assert frequency_to_musical_note(440.0).note_name == "A4"
    assert frequency_to_musical_note(440.0).cents == 0
    assert frequency_to_musical_note(261.6256).note_name == "C4"
    assert frequency_to_musical_note(880.0).note_name == "A5"
    assert not frequency_to_musical_note(float("nan")).valid
    assert not frequency_to_musical_note(5.0).valid


def test_harmonic_pitch_low_notes_and_edge_cases() -> None:
    """Nota musical por harmônicas deve acertar notas graves com harmônicos dominantes."""
    fs = 44100.0
    n = 4096
    t = np.arange(n, dtype=np.float64) / fs

    # 1. Voz grave (E2 = 82.41 Hz) com fundamental fraca e 3º/4º harmônicos dominantes
    f0_e2 = 82.4069
    low_voice = (
        0.06 * np.sin(2.0 * np.pi * f0_e2 * t)
        + 0.35 * np.sin(2.0 * np.pi * 2.0 * f0_e2 * t + 0.3)
        + 0.75 * np.sin(2.0 * np.pi * 3.0 * f0_e2 * t + 0.9)
        + 0.90 * np.sin(2.0 * np.pi * 4.0 * f0_e2 * t + 1.4)
        + 0.40 * np.sin(2.0 * np.pi * 5.0 * f0_e2 * t)
    )
    spec = compute_oscilloscope_spectrum(low_voice, fs)
    # Confirma que o pico FFT puro cairia no 4º harmônico (~329.6 Hz = E4), 2 oitavas acima
    assert spec.peak_frequency > 300.0

    pitch_low = estimate_harmonic_pitch(low_voice, fs)
    assert pitch_low.valid
    assert abs(pitch_low.fundamental_hz - f0_e2) < 0.5, f"Esperado ~82.41 Hz, obtido {pitch_low.fundamental_hz}"
    assert frequency_to_musical_note(pitch_low.fundamental_hz).note_name == "E2"
    assert pitch_low.harmonic_count >= 4

    # 2. Fundamental completamente ausente (A2 = 110 Hz, apenas 2f0, 3f0, 4f0, 5f0)
    missing_f0 = (
        0.55 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.95 * np.sin(2.0 * np.pi * 330.0 * t + 0.5)
        + 0.65 * np.sin(2.0 * np.pi * 440.0 * t + 1.1)
        + 0.30 * np.sin(2.0 * np.pi * 550.0 * t + 2.0)
    )
    pitch_missing = estimate_harmonic_pitch(missing_f0, fs)
    assert pitch_missing.valid
    assert abs(pitch_missing.fundamental_hz - 110.0) < 0.5, f"Obtido {pitch_missing.fundamental_hz}"
    assert frequency_to_musical_note(pitch_missing.fundamental_hz).note_name == "A2"

    # 3. Senoide pura (440 Hz = A4) não deve cair para sub-oitava (220 Hz)
    pure_a4 = 0.7 * np.sin(2.0 * np.pi * 440.0 * t)
    pitch_sine = estimate_harmonic_pitch(pure_a4, fs)
    assert pitch_sine.valid
    assert abs(pitch_sine.fundamental_hz - 440.0) < 0.3
    assert frequency_to_musical_note(pitch_sine.fundamental_hz).note_name == "A4"

    # 4. Silêncio e ruído branco puro devem ser rejeitados
    assert not estimate_harmonic_pitch(np.zeros(n), fs).valid
    rng = np.random.default_rng(123)
    assert not estimate_harmonic_pitch(0.2 * rng.normal(size=n), fs).valid


def test_chord_detection_polyphonic_and_naming() -> None:
    """Detector de acordes deve separar notas com harmônicos e evitar fantasmas."""
    fs = 44100.0
    n = 4096
    t = np.arange(n, dtype=np.float64) / fs

    def midi_hz(m: int) -> float:
        return 440.0 * (2.0 ** ((m - 69) / 12.0))

    def synth_piano(
        midi: int,
        amp: float = 0.30,
        harms: tuple[float, ...] = (1.0, 0.72, 0.45, 0.28, 0.16, 0.09),
        seed: int = 0,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        f0 = midi_hz(midi)
        sig = np.zeros_like(t)
        for h, ha in enumerate(harms, start=1):
            sig += amp * ha * np.sin(2.0 * np.pi * h * f0 * t + rng.uniform(0.0, 2.0 * np.pi))
        return sig

    # 1. Tríade maior de piano: C4 + E4 + G4 -> C
    c_maj = synth_piano(60, seed=60) + synth_piano(64, seed=64) + synth_piano(67, seed=67)
    res_c = estimate_chord_notes(c_maj, fs)
    assert res_c.valid
    assert res_c.notes_text == "C4 + E4 + G4", f"Obtido: {res_c.formatted}"
    assert res_c.chord_name == "C"
    assert res_c.formatted == "C4 + E4 + G4 (C)"

    # 2. Tríade menor: A3 + C4 + E4 -> Am
    a_min = synth_piano(57, seed=57) + synth_piano(60, seed=60) + synth_piano(64, seed=64)
    res_am = estimate_chord_notes(a_min, fs)
    assert res_am.valid
    assert res_am.formatted == "A3 + C4 + E4 (Am)", f"Obtido: {res_am.formatted}"

    # 3. Tétrade com sétima: G3 + B3 + D4 + F4 -> G7
    g7 = (
        synth_piano(55, seed=55)
        + synth_piano(59, seed=59)
        + synth_piano(62, seed=62)
        + synth_piano(65, seed=65)
    )
    res_g7 = estimate_chord_notes(g7, fs)
    assert res_g7.valid
    assert res_g7.formatted == "G3 + B3 + D4 + F4 (G7)", f"Obtido: {res_g7.formatted}"

    # 4. Inversão: E4 + G4 + C5 -> C/E
    c_inv = synth_piano(64, seed=64) + synth_piano(67, seed=67) + synth_piano(72, seed=72)
    res_inv = estimate_chord_notes(c_inv, fs)
    assert res_inv.valid
    assert res_inv.formatted == "E4 + G4 + C5 (C/E)", f"Obtido: {res_inv.formatted}"

    # 5. Power chord (quinta): C4 + G4 -> C5 (não deve gerar sub-oitava fantasma C3)
    c5 = synth_piano(60, seed=60) + synth_piano(67, seed=67)
    res_c5 = estimate_chord_notes(c5, fs)
    assert res_c5.valid
    assert res_c5.formatted == "C4 + G4 (C5)", f"Obtido: {res_c5.formatted}"

    # 6. Nota única rica em harmônicos não deve virar falso acorde
    single_c4 = synth_piano(60, amp=0.5, harms=(1.0, 0.85, 0.65, 0.45, 0.30, 0.18), seed=1)
    res_single = estimate_chord_notes(single_c4, fs)
    assert res_single.valid
    assert res_single.notes_text == "C4", f"Falso acorde em nota única: {res_single.formatted}"
    assert res_single.chord_name == ""

    # 7. Oitava real C4 + C5 deve detectar ambas as notas
    octave_c = synth_piano(60, amp=0.35, seed=10) + synth_piano(72, amp=0.35, seed=20)
    res_oct = estimate_chord_notes(octave_c, fs)
    assert res_oct.valid
    assert res_oct.notes_text == "C4 + C5", f"Obtido: {res_oct.formatted}"

    # 8. Desempate de nomeação por baixo (C6 vs Am7, Csus2 vs Gsus4)
    assert identify_chord_name([60, 64, 67, 69]) == "C6"
    assert identify_chord_name([57, 60, 64, 67]) == "Am7"
    assert identify_chord_name([60, 62, 67]) == "Csus2"
    assert identify_chord_name([55, 60, 62]) == "Gsus4"

    # 9. Silêncio e ruído branco devem ser rejeitados
    assert not estimate_chord_notes(np.zeros(n), fs).valid
    rng = np.random.default_rng(77)
    assert not estimate_chord_notes(0.2 * rng.normal(size=n), fs).valid


def test_save_capture_and_gui_offscreen() -> None:
    fs = 44100.0
    t = np.arange(4096, dtype=np.float64) / fs
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
    chord_sig = (
        0.30 * np.sin(2.0 * np.pi * 261.6256 * t)
        + 0.18 * np.sin(2.0 * np.pi * 523.2511 * t)
        + 0.30 * np.sin(2.0 * np.pi * 329.6276 * t)
        + 0.18 * np.sin(2.0 * np.pi * 659.2551 * t)
        + 0.30 * np.sin(2.0 * np.pi * 391.9954 * t)
        + 0.18 * np.sin(2.0 * np.pi * 783.9909 * t)
    )

    with tempfile.TemporaryDirectory() as tmp:
        saved = save_audio_capture(sig, fs, data_dir=tmp, source_label="Synthetic Test")
        assert saved["wav"].exists() and saved["wav"].stat().st_size > 4096
        assert ("mat" in saved and saved["mat"].exists()) or ("npz" in saved and saved["npz"].exists())

    # Testa instanciação, atualização e renderização PNG da janela Qt6 em modo offscreen
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from sound_oscilloscope import SoundOscilloscopeWindow

    app = QApplication.instance() or QApplication([])
    win = SoundOscilloscopeWindow(sample_rate=44100, fft_size=4096, auto_start_audio=False)
    win.process_frame(sig)

    # Toggles independentes de Pico e Nota afetam apenas o gráfico FFT (telemetria intacta)
    assert win.chk_show_peak.isChecked()
    assert win.chk_show_note.isChecked()
    assert win.chk_show_note.isEnabled()
    assert not win.chk_detect_chords.isChecked()

    win.chk_show_peak.setChecked(False)
    assert not win.fft_plot._show_peak
    assert win.fft_plot._show_note
    assert "PICO FFT" in win.txt_left.text()

    win.chk_show_peak.setChecked(True)
    win.chk_show_note.setChecked(False)
    assert win.fft_plot._show_peak
    assert not win.fft_plot._show_note
    assert "NOTA (HARMÔNICOS)" in win.txt_left.text()

    win.chk_show_note.setChecked(True)

    # Modo Detectar Acordes: desabilita Mostrar Nota, oculta nota monofônica e exibe acorde
    win.process_frame(chord_sig)
    win.chk_detect_chords.setChecked(True)
    assert not win.chk_show_note.isEnabled()
    assert not win.fft_plot._show_note
    assert win._chord is not None and win._chord.valid
    assert win._chord.formatted == "C4 + E4 + G4 (C)"
    assert win.fft_plot._chord_summary == "C4 + E4 + G4 (C)"
    assert "ACORDE (NOTAS)" in win.txt_left.text()
    assert "C4 + E4 + G4 (C)" in win.txt_left.text()

    # Testa alternância entre escala linear e logarítmica + Peak Hold com Acordes ativo
    win.chk_peak_hold.setChecked(True)
    win.cmb_fft_mode.setCurrentIndex(4)  # Log (20 Hz - 20 kHz)
    win.process_frame(chord_sig)

    pm = win.grab()
    assert pm.width() > 0 and pm.height() > 0

    # Desligar Acordes reabilita Mostrar Nota e restaura marcação monofônica
    win.chk_detect_chords.setChecked(False)
    assert win.chk_show_note.isEnabled()
    assert win.chk_show_note.isChecked()
    assert win.fft_plot._show_note
    assert win.fft_plot._chord_summary == ""
    assert "ACORDE (NOTAS)" not in win.txt_left.text()

    win.close()
    app.processEvents()


def test_audio_file_player_wav_mp3_and_gui() -> None:
    """Testa carregamento de .wav e .mp3, reprodução sincronizada, seek e GUI player."""
    fs = 44100
    dur_half = 0.5  # 0.5s em 220 Hz (A3) + 0.5s em 660 Hz (E5)
    n_half = int(fs * dur_half)
    t_half = np.arange(n_half, dtype=np.float64) / fs

    part1 = 0.6 * np.sin(2.0 * np.pi * 220.0 * t_half)
    part2 = 0.6 * np.sin(2.0 * np.pi * 660.0 * t_half)
    mono = np.concatenate((part1, part2))
    # Cria estéreo int16
    stereo = np.stack((mono, mono), axis=1)
    pcm16 = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "two_tones.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(fs)
            wf.writeframes(pcm16.tobytes())

        # 1. Carregamento WAV + janelas instantâneas via seek
        loaded_wav = load_audio_file(wav_path)
        assert loaded_wav.sample_rate == fs
        assert loaded_wav.channels == 2
        assert abs(loaded_wav.duration_sec - 1.0) < 0.01

        player = AudioFilePlayer(loaded_wav, enable_audio_output=False)
        player.seek_seconds(0.25)
        win1, _ = player.get_window(4096)
        spec1 = compute_oscilloscope_spectrum(win1, fs)
        assert abs(spec1.peak_frequency - 220.0) < 1.0, f"Esperado ~220 Hz, obtido {spec1.peak_frequency}"

        player.seek_seconds(0.75)
        win2, _ = player.get_window(4096)
        spec2 = compute_oscilloscope_spectrum(win2, fs)
        assert abs(spec2.peak_frequency - 660.0) < 1.0, f"Esperado ~660 Hz, obtido {spec2.peak_frequency}"

        # Testa avanço em tempo real (modo relógio silencioso) + pausa
        player.seek_seconds(0.0)
        player.play()
        time.sleep(0.12)
        pos_after = player.position_sec
        player.pause()
        assert pos_after > 0.04, f"Posição não avançou durante reprodução: {pos_after}"
        frozen = player.position_sample
        time.sleep(0.06)
        assert player.position_sample == frozen

        # Regressão: desmarcar Loop após ultrapassar a 1ª volta não deve saltar para o fim
        short_wav = Path(tmp) / "short.wav"
        short_pcm = pcm16[: int(fs * 0.15)]  # 0.15 s
        with wave.open(str(short_wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(fs)
            wf.writeframes(short_pcm.tobytes())
        p_loop = AudioFilePlayer(load_audio_file(short_wav), loop=True, enable_audio_output=False)
        p_loop.play()
        time.sleep(0.22)  # ~1.45 voltas
        p_loop.loop = False
        pos_after_unloop = p_loop.position_sample
        assert 0 < pos_after_unloop < p_loop.n_frames, (
            f"Desmarcar loop após 1ª volta saltou para borda: {pos_after_unloop}/{p_loop.n_frames}"
        )
        p_loop.close()

        # Regressão: WAV vazio deve falhar explicitamente
        empty_wav = Path(tmp) / "empty.wav"
        with wave.open(str(empty_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(fs)
            wf.writeframes(b"")
        try:
            load_audio_file(empty_wav)
            raise AssertionError("WAV vazio deveria lançar exceção")
        except (ValueError, RuntimeError):
            pass

        player.close()

        # 2. Carregamento MP3 via ffmpeg (quando disponível)
        if shutil.which("ffmpeg") is not None:
            mp3_path = Path(tmp) / "two_tones.mp3"
            enc = subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(wav_path), "-b:a", "192k", str(mp3_path)],
                check=False,
            )
            assert enc.returncode == 0 and mp3_path.exists()
            loaded_mp3 = load_audio_file(mp3_path)
            assert loaded_mp3.sample_rate == fs
            assert loaded_mp3.duration_sec > 0.9
            p_mp3 = AudioFilePlayer(loaded_mp3, enable_audio_output=False)
            p_mp3.seek_seconds(0.25)
            w_mp3, _ = p_mp3.get_window(4096)
            assert abs(compute_oscilloscope_spectrum(w_mp3, fs).peak_frequency - 220.0) < 2.0
            p_mp3.close()

        # 3. Integração GUI offscreen no modo Player
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from sound_oscilloscope import SoundOscilloscopeWindow

        app = QApplication.instance() or QApplication([])
        win = SoundOscilloscopeWindow(sample_rate=44100, fft_size=4096, auto_start_audio=False)
        win.open_audio_file(wav_path, auto_play=False, enable_audio_output=False)
        assert win.player is not None
        assert not win.player_bar.isHidden()

        # Simula seek para a segunda metade (660 Hz = E5)
        win.sld_seek.setValue(7500)
        assert win._pitch is not None and win._pitch.valid
        assert frequency_to_musical_note(win._pitch.fundamental_hz).note_name == "E5"

        pm = win.grab()
        assert pm.width() > 0 and pm.height() > 0

        win._exit_file_mode(restart_mic=False)
        assert win.player is None
        assert win.player_bar.isHidden()
        assert win.video_dock.isHidden()

        # 4. Carregamento de formatos extras de áudio (.flac, .ogg) e vídeo (.mp4 + dock/PiP)
        for ext in (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aiff", ".wma"):
            assert ext in SUPPORTED_AUDIO_EXTENSIONS
        for ext in (".mp4", ".mkv", ".webm", ".mov", ".avi"):
            assert ext in SUPPORTED_VIDEO_EXTENSIONS

        if shutil.which("ffmpeg") is not None:
            from PySide6.QtCore import Qt

            flac_path = Path(tmp) / "tone.flac"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(wav_path), str(flac_path)],
                check=True,
            )
            loaded_flac = load_audio_file(flac_path)
            assert not loaded_flac.has_video
            assert loaded_flac.sample_rate == fs

            mp4_path = Path(tmp) / "clip.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=navy:s=160x90:d=1.0:r=25",
                    "-i",
                    str(wav_path),
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(mp4_path),
                ],
                check=True,
            )
            loaded_vid = load_audio_file(mp4_path)
            assert loaded_vid.has_video is True
            assert loaded_vid.duration_sec > 0.85

            win.open_audio_file(mp4_path, auto_play=False, enable_audio_output=False)
            assert not win.video_dock.isHidden()
            assert not win.chk_show_video.isHidden()
            assert not win.btn_pip.isHidden()
            assert not win.video_dock.isFloating()

            # Testa botões rápidos de acoplamento (Esquerda, Topo, Direita)
            win.video_dock.btn_dock_left.click()
            assert win.plots_host.dockWidgetArea(win.video_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
            win.video_dock.btn_dock_top.click()
            assert win.plots_host.dockWidgetArea(win.video_dock) == Qt.DockWidgetArea.TopDockWidgetArea
            win.video_dock.btn_dock_right.click()
            assert win.plots_host.dockWidgetArea(win.video_dock) == Qt.DockWidgetArea.RightDockWidgetArea

            # Testa modo janela solta Picture-in-Picture (PiP), emissão única do sinal e retorno ao dock
            pip_events: list[bool] = []
            win.video_dock.pip_toggled.connect(pip_events.append)

            win.btn_pip.click()
            app.processEvents()
            assert win.video_dock.isFloating()
            assert win.video_dock.btn_pip.isChecked()
            assert bool(win.video_dock.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
            assert pip_events == [True], f"pip_toggled emitido em duplicidade: {pip_events}"

            win.btn_pip.click()
            app.processEvents()
            assert not win.video_dock.isFloating()
            assert not win.video_dock.btn_pip.isChecked()
            assert not bool(win.video_dock.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
            assert pip_events == [True, False], f"pip_toggled emitido em duplicidade: {pip_events}"
            win.video_dock.pip_toggled.disconnect(pip_events.append)

            # Regressão: sample_rate inicial diferente de 44100 atualiza rótulo Nyquist no startup
            win48 = SoundOscilloscopeWindow(sample_rate=48000, fft_size=4096, auto_start_audio=False)
            assert "24.00 kHz" in win48.cmb_fft_mode.itemText(3)
            win48.close()

            # Seek na primeira metade do vídeo (220 Hz = A3)
            win.sld_seek.setValue(2500)
            assert win._pitch is not None and win._pitch.valid
            assert frequency_to_musical_note(win._pitch.fundamental_hz).note_name == "A3"

            # Ocultar pelo botão × do dock sincroniza com o checkbox Vídeo
            win.video_dock.btn_hide.click()
            assert win.video_dock.isHidden()
            assert not win.chk_show_video.isChecked()
            win.chk_show_video.setChecked(True)
            assert not win.video_dock.isHidden()

            pm_vid = win.grab()
            assert pm_vid.width() > 0 and pm_vid.height() > 0

            win._exit_file_mode(restart_mic=False)
            assert win.video_dock.isHidden()
            assert win.chk_show_video.isHidden()
            assert win.btn_pip.isHidden()

        win.close()
        app.processEvents()


def test_modular_pipeline_and_lite_profiles() -> None:
    """Pipeline modular deve pular estágios desativados e perfis leves devem poupar CPU."""
    fs = 44100.0
    n = 2048
    t = np.arange(n, dtype=np.float64) / fs
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t) + 0.2 * np.sin(2.0 * np.pi * 880.0 * t)

    # 1. Pipeline mínimo (Só FFT + métricas): pula trigger, ACF, pitch e acordes
    res_min = analyze_audio_frame(
        sig,
        fs,
        config=AnalysisConfig(
            enable_waveform=False,
            enable_acf=False,
            enable_pitch=False,
            enable_chords=False,
            enable_metrics=True,
        ),
    )
    assert abs(res_min.spectrum.peak_frequency - 440.0) < 1.0
    assert res_min.trigger is None
    assert res_min.period is None
    assert res_min.pitch is None
    assert res_min.chord is None
    assert res_min.metrics is not None

    # 2. Onda alinhada sem ACF (usado no modo Leve)
    res_no_acf = analyze_audio_frame(
        sig,
        fs,
        config=AnalysisConfig(
            enable_waveform=True,
            enable_acf=False,
            enable_pitch=False,
            enable_chords=False,
            enable_metrics=True,
        ),
    )
    assert res_no_acf.trigger is not None
    assert res_no_acf.period is not None
    assert res_no_acf.period.method == "skipped"
    assert res_no_acf.period.y_plot.size > 0
    assert res_no_acf.pitch is None

    # 3. GUI offscreen: inicia em modo Leve (--lite) e alterna para Só FFT e Completo
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from sound_oscilloscope import SoundOscilloscopeWindow

    app = QApplication.instance() or QApplication([])
    win = SoundOscilloscopeWindow(sample_rate=44100, auto_start_audio=False, profile="lite")
    assert win.fft_size == PERFORMANCE_PROFILES["lite"].fft_size == 2048
    assert not win.chk_show_note.isChecked()
    assert not win.chk_detect_chords.isChecked()
    assert not win.fft_plot._antialiasing
    assert not win.wave_plot.isHidden()

    # Em modo leve com Mostrar Nota desmarcado, pitch e ACF são pulados
    win.process_frame(sig)
    assert win._pitch is None
    assert win._per is not None and win._per.method == "skipped"
    assert "desativado (modo leve)" in win.txt_left.text()

    # Ligar Mostrar Nota sob demanda dentro do modo leve calcula pitch imediatamente
    win.chk_show_note.setChecked(True)
    assert win._pitch is not None and win._pitch.valid
    assert frequency_to_musical_note(win._pitch.fundamental_hz).note_name == "A4"

    # Alternar para Só FFT (Ultra Leve) oculta o gráfico de forma de onda e pula trigger/ACF
    win.apply_profile("fft_only")
    assert win.wave_plot.isHidden()
    assert not win.sld_win.isEnabled()
    assert win._trig is None and win._per is None
    assert "Só FFT (onda oculta)" in win.txt_left.text()
    pm_fft_only = win.grab()
    assert pm_fft_only.width() > 0 and pm_fft_only.height() > 0

    # Retornar para Completo restaura onda, 4096 amostras, antialiasing e pitch/ACF
    win.apply_profile("full")
    assert not win.wave_plot.isHidden()
    assert win.fft_size == 4096
    assert win.fft_plot._antialiasing
    assert win._trig is not None and win._per is not None and win._per.is_periodic
    assert win._pitch is not None and win._pitch.valid

    win.close()
    app.processEvents()


def test_responsive_layout_and_telemetry_toggle() -> None:
    """Layout responsivo, gráficos dockáveis (empilhados por padrão + PiP) e perfis 30/60/120 FPS."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QBoxLayout
    from sound_oscilloscope import SoundOscilloscopeWindow
    from src.ui import LayoutTier, classify_layout_tier

    assert classify_layout_tier(480) == LayoutTier.COMPACT
    assert classify_layout_tier(960) == LayoutTier.MEDIUM
    assert classify_layout_tier(1280) == LayoutTier.WIDE
    assert classify_layout_tier(1920) == LayoutTier.FULL

    assert PERFORMANCE_PROFILES["smooth"].fps == 60
    assert PERFORMANCE_PROFILES["smooth"].chunk_size == 512
    assert PERFORMANCE_PROFILES["turbo"].fps == 120
    assert PERFORMANCE_PROFILES["turbo"].chunk_size == 256
    assert PERFORMANCE_PROFILES["full"].fps == 30

    app = QApplication.instance() or QApplication([])
    win = SoundOscilloscopeWindow(sample_rate=44100, fft_size=4096, auto_start_audio=False)

    # Perfil padrão: Fluido (60 FPS) + telemetria oculta por padrão + gráficos empilhados
    assert win._profile.key == "smooth"
    assert win._effective_fps() == 60
    assert win._effective_chunk_size() == 512
    assert not win.btn_toggle_telemetry.isChecked()
    assert win.telemetry_panel.isHidden()
    assert win._plots_orientation == Qt.Orientation.Vertical

    fs = 44100.0
    t = np.arange(4096, dtype=np.float64) / fs
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
    win.process_frame(sig)
    win.show()

    def assert_no_sibling_overlap(widgets: list) -> None:
        vis = [w for w in widgets if w.isVisible()]
        for i in range(len(vis)):
            gi = vis[i].geometry()
            assert gi.width() > 0 and gi.height() > 0
            for j in range(i + 1, len(vis)):
                gj = vis[j].geometry()
                assert not gi.intersects(gj), (
                    f"Sobreposição detectada entre {vis[i].objectName() or vis[i].__class__.__name__} "
                    f"{gi} e {vis[j].objectName() or vis[j].__class__.__name__} {gj}"
                )

    scenarios = [
        (480, 960, LayoutTier.COMPACT, QBoxLayout.Direction.TopToBottom, QBoxLayout.Direction.TopToBottom),
        (960, 1000, LayoutTier.MEDIUM, QBoxLayout.Direction.TopToBottom, QBoxLayout.Direction.LeftToRight),
        (1200, 900, LayoutTier.WIDE, QBoxLayout.Direction.LeftToRight, QBoxLayout.Direction.LeftToRight),
        (1440, 1000, LayoutTier.FULL, QBoxLayout.Direction.LeftToRight, QBoxLayout.Direction.LeftToRight),
    ]

    for w, h, expected_tier, expected_bar_dir, expected_tel_dir in scenarios:
        win.resize(w, h)
        app.processEvents()
        app.processEvents()

        assert win._layout_tier == expected_tier
        assert win.top_bar_layout.direction() == expected_bar_dir
        assert win.bottom_layout.direction() == expected_bar_dir

        # Por padrão, Forma de Onda permanece acima do Espectro FFT em todos os tamanhos
        assert win.wave_dock.geometry().top() < win.fft_dock.geometry().top()

        # Verifica zero sobreposição e limites dentro da janela em cada barra
        assert_no_sibling_overlap([win.lbl_src, win.cmb_source, win.btn_refresh_src, win.btn_open_file])
        assert_no_sibling_overlap([win.lbl_fft_mode, win.cmb_fft_mode, win.lbl_fft_size, win.cmb_fft_size])
        assert_no_sibling_overlap([
            win._profile_group,
            win.lbl_fft_opts,
            win.chk_show_peak,
            win.chk_show_note,
            win.chk_detect_chords,
            win._trailing_opts_group,
        ])
        assert_no_sibling_overlap([win.btn_pause, win.btn_save])
        assert win.actions_container.mapTo(win, win.btn_save.geometry().bottomRight()).x() <= w

        # Abre telemetria e valida colunas (1 coluna em 25%, 2 colunas em >= 820px)
        win.btn_toggle_telemetry.setChecked(True)
        app.processEvents()
        assert not win.telemetry_panel.isHidden()
        assert win.telemetry_cols.direction() == expected_tel_dir
        assert_no_sibling_overlap([win.txt_left, win.txt_right])

        # Fecha pelo botão × do painel escuro
        win.btn_hide_telemetry.click()
        app.processEvents()
        assert win.telemetry_panel.isHidden()
        assert not win.btn_toggle_telemetry.isChecked()

    # Alternância em 1 clique para Lado a Lado (ultrawide) e retorno para Empilhado
    win.resize(1440, 900)
    app.processEvents()
    win.fft_dock.btn_toggle_layout.click()
    app.processEvents()
    assert win._plots_orientation == Qt.Orientation.Horizontal
    assert win.wave_dock.geometry().left() < win.fft_dock.geometry().left()

    win.wave_dock.btn_toggle_layout.click()
    app.processEvents()
    assert win._plots_orientation == Qt.Orientation.Vertical
    assert win.wave_dock.geometry().top() < win.fft_dock.geometry().top()

    # Modo PiP destacável nos gráficos e reacoplamento
    win.fft_dock.btn_pip.click()
    app.processEvents()
    assert win.fft_dock.isFloating()
    assert bool(win.fft_dock.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    win.fft_dock.btn_pip.click()
    app.processEvents()
    assert not win.fft_dock.isFloating()

    # Colapso total da forma de onda arrastando o separador até o topo (0 px) no modo Fluido/Completo
    win.plots_host.resizeDocks([win.wave_dock, win.fft_dock], [1, 899], Qt.Orientation.Vertical)
    app.processEvents()
    assert win.wave_plot.height() == 0
    assert not win._is_waveform_active()
    win.process_frame(sig, force_full=True)
    assert win._trig is None  # economiza DSP enquanto colapsado

    # Menu de contexto (botão direito) funcional para ocultar e reexibir gráficos
    ctx_menu = win.plots_host.createPopupMenu()
    act_wave = win.wave_dock.toggleViewAction()
    act_fft = win.fft_dock.toggleViewAction()
    assert act_wave in ctx_menu.actions() and act_wave.isEnabled()
    assert act_fft in ctx_menu.actions() and act_fft.isEnabled()

    # Desmarcar Forma de Onda pelo menu oculta o dock e desabilita sliders de Zoom/Pan
    act_wave.trigger()
    app.processEvents()
    assert win.wave_dock.isHidden()
    assert not win.sld_win.isEnabled()

    # Remarcar Forma de Onda reexibe o dock e restaura altura útil (mesmo após colapso a 0 px)
    act_wave.trigger()
    app.processEvents()
    app.processEvents()
    win._ensure_visible_plots_sized()
    app.processEvents()
    assert not win.wave_dock.isHidden()
    assert win.wave_plot.height() >= 48
    assert win.sld_win.isEnabled()
    assert win._is_waveform_active()

    # Perfil Turbo (120 FPS) e Completo (30 FPS)
    win.apply_profile("turbo")
    assert win._effective_fps() == 120
    assert win._effective_chunk_size() == 256
    assert win._timer.interval() <= 9

    win.apply_profile("full")
    assert win._effective_fps() == 30
    assert win._effective_chunk_size() == 1024

    # Em modo compacto + Só FFT, sliders desabilitados de Zoom/Pan e dock da onda são ocultados
    win.resize(480, 960)
    app.processEvents()
    win.apply_profile("fft_only")
    app.processEvents()
    assert win.zoom_pan_container.isHidden()
    assert win.wave_dock.isHidden()

    win.apply_profile("smooth")
    app.processEvents()
    assert not win.zoom_pan_container.isHidden()
    assert not win.wave_dock.isHidden()

    win.close()
    app.processEvents()


def test_stft_spectrogram_and_rolling_buffer() -> None:
    """Verifica STFT tempo-frequência em sinal variável e buffer deslizante ao vivo."""
    fs = 44100.0
    n_half = 22050  # 0.5 s cada segmento
    t1 = np.arange(n_half, dtype=np.float64) / fs
    t2 = np.arange(n_half, dtype=np.float64) / fs
    sig = np.concatenate([
        0.5 * np.sin(2.0 * np.pi * 440.0 * t1),
        0.5 * np.sin(2.0 * np.pi * 1320.0 * t2),
    ])

    stft = compute_stft_spectrogram(sig, fs, n_fft=2048, hop_size=512)
    assert stft.n_frames > 40
    assert stft.n_bins == 1025
    assert stft.mag_dbfs.shape == (stft.n_bins, stft.n_frames)

    # Primeiro quarto (~0.25 s) deve ter pico em ~440 Hz (considerando scalloping loss <= 1.42 dB da Hann fora de bin)
    col_early = stft.n_frames // 4
    f_early = float(stft.freq_axis[1 + int(np.argmax(stft.mag_dbfs[1:, col_early]))])
    db_early = float(np.max(stft.mag_dbfs[1:, col_early]))
    assert abs(f_early - 440.0) < 25.0, f"Esperado ~440 Hz, obtido {f_early}"
    assert -7.6 <= db_early <= -5.8, f"Esperado ~-6 a -7.4 dBFS (Hann fora de bin), obtido {db_early}"

    # Senoide exata em bin (fs=8192, n_fft=512 -> bin 32 = 512 Hz) com amp 1.0 deve atingir 0 dBFS
    idx_ex = np.arange(2048, dtype=np.float64)
    stft_ex = compute_stft_spectrogram(np.sin(2.0 * np.pi * 32.0 * idx_ex / 512.0), 8192.0, n_fft=512, hop_size=256)
    assert abs(float(stft_ex.mag_dbfs[32, 1])) < 0.02

    # Último quarto (~0.75 s) deve ter pico em ~1320 Hz
    col_late = (3 * stft.n_frames) // 4
    f_late = float(stft.freq_axis[1 + int(np.argmax(stft.mag_dbfs[1:, col_late]))])
    assert abs(f_late - 1320.0) < 25.0, f"Esperado ~1320 Hz, obtido {f_late}"

    # RollingStftBuffer: wrap circular e filtragem por janela temporal
    buf = RollingStftBuffer(max_columns=16)
    spec = compute_oscilloscope_spectrum(sig[:2048], fs)
    for i in range(25):
        buf.push(spec.freq_axis, spec.mag_dbfs, float(i) * 0.2, sample_rate=fs, n_fft=2048)
    assert buf.count == 16
    t_rel, freqs, mat = buf.get_snapshot(window_sec=1.0)
    assert freqs.size == spec.freq_axis.size
    assert mat.shape[0] == freqs.size and mat.shape[1] == t_rel.size
    assert abs(float(t_rel[-1])) < 1e-9
    assert float(t_rel[0]) >= -1.25


def test_spectrogram_window_live_and_media_gui() -> None:
    """Testa janela dedicada STFT nos modos Ao Vivo e Mídia (áudio/vídeo) com seek sincronizado."""
    from PySide6.QtWidgets import QApplication
    from sound_oscilloscope import SoundOscilloscopeWindow

    app = QApplication.instance() or QApplication([])
    win = SoundOscilloscopeWindow(auto_start_audio=False, open_spectrogram=True)
    try:
        app.processEvents()
        stft_win = win.spectrogram_window
        assert stft_win.isVisible()
        assert win.btn_spectrogram.isChecked()
        assert not stft_win._is_media_mode

        # Empurra quadros ao vivo e renderiza em linear e log + troca de paleta
        fs = 44100.0
        t = np.arange(4096, dtype=np.float64) / fs
        for k in range(4):
            freq = 440.0 + k * 220.0
            win.process_frame(0.5 * np.sin(2.0 * np.pi * freq * t), force_full=True)
        app.processEvents()
        assert stft_win._live_buffer.count >= 4

        stft_win.cmb_colormap.setCurrentText("Viridis")
        stft_win.cmb_freq_mode.setCurrentIndex(4)  # Escala log
        app.processEvents()
        pix_live = stft_win.plot.grab()
        assert not pix_live.isNull() and pix_live.width() > 0

        # Modo Mídia: WAV com 440 Hz na 1ª metade e 880 Hz na 2ª metade
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "sweep_test.wav"
            sr = 22050
            half = sr  # 1.0 s cada
            t_seg = np.arange(half, dtype=np.float64) / sr
            pcm = np.concatenate([
                0.6 * np.sin(2.0 * np.pi * 440.0 * t_seg),
                0.6 * np.sin(2.0 * np.pi * 880.0 * t_seg),
            ])
            pcm16 = np.clip(np.round(pcm * 32767.0), -32768, 32767).astype("<i2")
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())

            win.open_audio_file(wav_path, auto_play=False, enable_audio_output=False)
            app.processEvents()
            assert stft_win._is_media_mode
            assert stft_win._media_stft is not None and stft_win._media_stft.n_frames > 10

            # Seek clicando/emitindo na janela STFT para t = 1.5 s (região de 880 Hz)
            stft_win.seek_requested.emit(1.5)
            app.processEvents()
            assert abs(stft_win._playhead_sec - 1.5) < 0.05
            assert win._spec is not None and abs(win._spec.peak_frequency - 880.0) < 5.0

            # Alterna visualização temporal e renderiza
            stft_win.cmb_time_view.setCurrentIndex(1)  # Seguir (10 s)
            app.processEvents()
            pix_media = stft_win.plot.grab()
            assert not pix_media.isNull() and pix_media.width() > 0

            # Voltar para modo ao vivo atualiza a janela STFT
            win._exit_file_mode(restart_mic=False)
            app.processEvents()
            assert not stft_win._is_media_mode
    finally:
        win.close()
        app.processEvents()


def main() -> None:
    test_trigger_and_period_sine_440hz()
    test_period_complex_harmonic_tone()
    test_spectrum_scaling_and_parabolic_peak()
    test_audio_metrics_and_musical_notes()
    test_harmonic_pitch_low_notes_and_edge_cases()
    test_chord_detection_polyphonic_and_naming()
    test_modular_pipeline_and_lite_profiles()
    test_responsive_layout_and_telemetry_toggle()
    test_save_capture_and_gui_offscreen()
    test_audio_file_player_wav_mp3_and_gui()
    test_stft_spectrogram_and_rolling_buffer()
    test_spectrogram_window_live_and_media_gui()
    print("Todos os testes do Sound Analyzer passaram com sucesso!")


if __name__ == "__main__":
    main()
