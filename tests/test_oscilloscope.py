#!/usr/bin/env python3
"""Testes automatizados do Sound Analyzer Mini (branch fft-only).

Execute na raiz do projeto:
  QT_QPA_PLATFORM=offscreen python3 tests/test_oscilloscope.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sound_oscilloscope import build_arg_parser
from src.metrics import compute_audio_metrics
from src.spectral import compute_oscilloscope_spectrum
from src.triggering import detect_signal_trigger


def test_trigger_sine_and_silence() -> None:
    fs = 44100.0
    n = 2048
    t = np.arange(n, dtype=np.float64) / fs
    samples = 0.8 * np.sin(2.0 * np.pi * 440.0 * t + 0.7)

    trig = detect_signal_trigger(samples)
    assert trig.trig_str == "AUTO (Travado)"
    assert trig.rising_crossings.size >= 15
    assert trig.trig_idx <= n // 2

    trig_silent = detect_signal_trigger(np.zeros(n, dtype=np.float64))
    assert trig_silent.trig_idx == 0
    assert "Silêncio" in trig_silent.trig_str


def test_spectrum_scaling_peak_and_toggle() -> None:
    fs = 8192.0
    n = 4096
    idx = np.arange(n, dtype=np.float64)

    # Nyquist com amplitude 1.0 deve atingir 0 dBFS exato
    nyq = (-1.0) ** idx
    spec_nyq = compute_oscilloscope_spectrum(nyq, fs)
    assert abs(spec_nyq.mag_dbfs[-1]) < 1e-9, f"Nyquist dBFS={spec_nyq.mag_dbfs[-1]}"

    # Senoide exata em bin (128 Hz = bin 64) com amplitude 1.0 -> 0 dBFS
    sine_bin = np.sin(2.0 * np.pi * 64.0 * idx / n)
    spec_bin = compute_oscilloscope_spectrum(sine_bin, fs)
    assert abs(spec_bin.peak_dbfs) < 0.01
    assert abs(spec_bin.peak_frequency - 128.0) < 0.05

    # Interpolação parabólica sub-bin para 440 Hz em 44100 Hz (4096 amostras)
    fs_audio = 44100.0
    t = np.arange(4096, dtype=np.float64) / fs_audio
    f_offbin = 440.0
    sig = 0.5 * np.sin(2.0 * np.pi * f_offbin * t)
    spec_off = compute_oscilloscope_spectrum(sig, fs_audio, detect_peak=True)
    assert abs(spec_off.peak_frequency - f_offbin) < 0.35, f"Obtido {spec_off.peak_frequency}"
    assert spec_off.mag_dbfs[0] < -90.0, f"DC leakage excessivo: {spec_off.mag_dbfs[0]}"

    # Quando detect_peak=False, espectro continua válido e pico retorna NaN
    spec_nopeak = compute_oscilloscope_spectrum(sig, fs_audio, detect_peak=False)
    assert spec_nopeak.mag_dbfs.size == spec_off.mag_dbfs.size
    assert math.isnan(spec_nopeak.peak_frequency)
    assert math.isnan(spec_nopeak.peak_dbfs)


def test_basic_audio_metrics() -> None:
    fs = 44100.0
    t = np.arange(2048, dtype=np.float64) / fs
    sine = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    m = compute_audio_metrics(sine)
    expected_rms_db = 20.0 * math.log10(0.5 / math.sqrt(2.0))
    assert abs(m.rms_dbfs - expected_rms_db) < 0.15
    assert abs(m.peak_dbfs - (-6.02)) < 0.1
    assert abs(m.vpp - 1.0) < 0.01
    assert not m.is_clipping

    clipped = np.clip(1.5 * np.sin(2.0 * np.pi * 1000.0 * t), -1.0, 1.0)
    assert compute_audio_metrics(clipped).is_clipping

    empty = compute_audio_metrics(np.empty(0, dtype=np.float64))
    assert empty.rms_dbfs == -120.0
    assert not empty.is_clipping


def test_cli_flags_parsing() -> None:
    parser = build_arg_parser()

    defaults = parser.parse_args([])
    assert defaults.fps == 30
    assert defaults.samples == 2048
    assert defaults.antialiasing is False
    assert defaults.rate == 44100
    assert defaults.no_peak is False

    custom = parser.parse_args(
        ["--fps", "60", "--samples", "4096", "--antialiasing", "--rate", "48000", "--no-peak"]
    )
    assert custom.fps == 60
    assert custom.samples == 4096
    assert custom.antialiasing is True
    assert custom.rate == 48000
    assert custom.no_peak is True

    alias = parser.parse_args(["--fft-size", "1024", "--no-antialiasing"])
    assert alias.samples == 1024
    assert alias.antialiasing is False


def test_pruned_modules_absent() -> None:
    removed_paths = [
        ROOT / "sound_capture.py",
        ROOT / "src" / "analysis",
        ROOT / "src" / "audio" / "file_player.py",
        ROOT / "src" / "spectral" / "chord_detector.py",
        ROOT / "src" / "spectral" / "harmonic_pitch.py",
        ROOT / "src" / "triggering" / "period.py",
        ROOT / "src" / "ui" / "plot_dock.py",
        ROOT / "src" / "ui" / "responsive.py",
        ROOT / "src" / "ui" / "video_dock.py",
    ]
    for path in removed_paths:
        assert not path.exists(), f"Módulo desnecessário ainda presente: {path}"


def test_mini_gui_offscreen() -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from sound_oscilloscope import MiniSoundAnalyzerWindow

    app = QApplication.instance() or QApplication([])
    win = MiniSoundAnalyzerWindow(
        sample_rate=44100,
        sample_count=4096,
        fps=60,
        antialiasing=True,
        detect_peak=True,
        auto_start_audio=False,
    )
    try:
        assert win.fps == 60
        assert win.sample_count == 4096
        assert win.antialiasing is True
        assert "60 FPS" in win.lbl_cfg_badge.text()
        assert "4096 am." in win.lbl_cfg_badge.text()
        assert "AA On" in win.lbl_cfg_badge.text()

        t = np.arange(4096, dtype=np.float64) / 44100.0
        sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        win.process_frame(sig)
        app.processEvents()

        # Telemetria básica com pico detectado
        assert win._spec is not None and abs(win._spec.peak_frequency - 440.0) < 0.35
        assert "Hz (" in win.lbl_tel_fft.text(), win.lbl_tel_fft.text()
        assert "RMS:" in win.lbl_tel_level.text()
        assert "Clip: OK" in win.lbl_tel_level.text()
        assert win.fft_plot._show_peak is True

        # Desativar detecção de pico
        win.chk_detect_peak.setChecked(False)
        app.processEvents()
        assert "desativado" in win.lbl_tel_fft.text()
        assert win.fft_plot._show_peak is False

        # Reativar detecção de pico
        win.chk_detect_peak.setChecked(True)
        app.processEvents()
        assert win._spec is not None and abs(win._spec.peak_frequency - 440.0) < 0.35
        assert "Hz (" in win.lbl_tel_fft.text(), win.lbl_tel_fft.text()
        assert win.fft_plot._show_peak is True

        # Troca para escala logarítmica e renderização offscreen
        win.cmb_fft_mode.setCurrentIndex(4)
        app.processEvents()
        pix = win.grab()
        assert not pix.isNull() and pix.width() > 0 and pix.height() > 0

        # Sinal com clipping
        win.process_frame(np.clip(1.5 * np.sin(2.0 * np.pi * 440.0 * t), -1.0, 1.0))
        app.processEvents()
        assert "CLIPPING!" in win.lbl_tel_level.text()

        # Botão Pausar/Continuar
        win.btn_pause.setChecked(True)
        assert win.btn_pause.text() == "Continuar"
        win.btn_pause.setChecked(False)
        assert win.btn_pause.text() == "Pausar"
    finally:
        win.close()


def main() -> None:
    tests = [
        test_trigger_sine_and_silence,
        test_spectrum_scaling_peak_and_toggle,
        test_basic_audio_metrics,
        test_cli_flags_parsing,
        test_pruned_modules_absent,
        test_mini_gui_offscreen,
    ]
    for fn in tests:
        fn()
        print(f"[OK] {fn.__name__}")
    print(f"\nTodos os {len(tests)} testes passaram com sucesso!")


if __name__ == "__main__":
    main()
