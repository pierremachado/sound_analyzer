#!/usr/bin/env python3
"""Testes automatizados do Song Analyzer (DSP, métricas, salvamento e GUI offscreen).

Portado e expandido de `testOscilloscope.m` (pbl2-pds/tools/octave/tests).
Execute na raiz do projeto:
  QT_QPA_PLATFORM=offscreen python3 tests/test_oscilloscope.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mic_capture import save_audio_capture
from src.metrics import compute_audio_metrics, frequency_to_musical_note
from src.spectral import compute_oscilloscope_spectrum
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
    fs_audio = 44100.0
    t = np.arange(4096, dtype=np.float64) / fs_audio
    f_offbin = 440.0  # bin = 40.868 (não inteiro!)
    spec_off = compute_oscilloscope_spectrum(0.5 * np.sin(2.0 * np.pi * f_offbin * t), fs_audio)
    assert abs(spec_off.peak_frequency - f_offbin) < 0.35, (
        f"Interpolação parabólica imprecisa: {spec_off.peak_frequency}"
    )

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


def test_save_capture_and_gui_offscreen() -> None:
    fs = 44100.0
    t = np.arange(4096, dtype=np.float64) / fs
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)

    with tempfile.TemporaryDirectory() as tmp:
        saved = save_audio_capture(sig, fs, data_dir=tmp, source_label="Synthetic Test")
        assert saved["wav"].exists() and saved["wav"].stat().st_size > 4096
        assert ("mat" in saved and saved["mat"].exists()) or ("npz" in saved and saved["npz"].exists())

    # Testa instanciação, atualização e renderização PNG da janela Qt6 em modo offscreen
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from mic_oscilloscope import MicOscilloscopeWindow

    app = QApplication.instance() or QApplication([])
    win = MicOscilloscopeWindow(sample_rate=44100, fft_size=4096, auto_start_audio=False)
    win.process_frame(sig)

    # Testa alternância entre escala linear e logarítmica + Peak Hold
    win.chk_peak_hold.setChecked(True)
    win.cmb_fft_mode.setCurrentIndex(4)  # Log (20 Hz - 20 kHz)
    win.process_frame(sig)

    pm = win.grab()
    assert pm.width() > 0 and pm.height() > 0
    win.close()
    app.processEvents()


def main() -> None:
    test_trigger_and_period_sine_440hz()
    test_period_complex_harmonic_tone()
    test_spectrum_scaling_and_parabolic_peak()
    test_audio_metrics_and_musical_notes()
    test_save_capture_and_gui_offscreen()
    print("Todos os testes do Song Analyzer passaram com sucesso!")


if __name__ == "__main__":
    main()
