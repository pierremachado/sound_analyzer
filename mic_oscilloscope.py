#!/usr/bin/env python3
"""MIC_OSCILLOSCOPE - Osciloscópio Digital e Analisador FFT de Áudio em Tempo Real.

Portado e adaptado de `uart_oscilloscope.m` (pbl2-pds/tools/octave) para análise
em tempo real da entrada de microfone (ou monitor do sistema) em Python + Qt6:
  1. Forma de onda no tempo alinhada por Trigger Auto (com Zoom e Pan)
  2. Espectro de Magnitude via FFT (dBFS) em escala linear ou logarítmica + Peak Hold
  3. Painel de telemetria de áudio: Pico FFT, Nota Musical (cents), Fundamental (ACF),
     RMS/Pico dBFS, Crest Factor, ZCR, Centróide Espectral e detecção de Clipping
  4. Captura e salvamento imediato em data/ (.wav + .mat) e outputs/ (_osc.png)
"""

from __future__ import annotations

import math
from pathlib import Path
import signal
import sys
from typing import Optional
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mic_capture import save_audio_capture
from src.audio import AudioInputStream, AudioSource, list_audio_inputs
from src.metrics import compute_audio_metrics, frequency_to_musical_note
from src.spectral import (
    HarmonicPitchResult,
    SpectrumResult,
    compute_oscilloscope_spectrum,
    estimate_harmonic_pitch,
)
from src.triggering import PeriodResult, TriggerResult, detect_signal_trigger, estimate_signal_period
from src.ui import SpectrumPlotWidget, WaveformPlotWidget


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DEFAULT_SAMPLE_RATE = 44100
DEFAULT_FFT_SIZE = 4096
DEFAULT_CHUNK_SIZE = 1024
UI_REFRESH_MS = 30  # ~33 FPS

FFT_VIEW_MODES: list[tuple[str, float, float, bool]] = [
    ("0 - 2 kHz (Voz / Graves)", 0.0, 2000.0, False),
    ("0 - 5 kHz (Instrumentos)", 0.0, 5000.0, False),
    ("0 - 10 kHz (Banda Larga)", 0.0, 10000.0, False),
    ("0 - Nyquist (22.05 kHz)", 0.0, DEFAULT_SAMPLE_RATE / 2.0, False),
    ("Log (20 Hz - 20 kHz)", 20.0, 20000.0, True),
]


class MicOscilloscopeWindow(QMainWindow):
    """Janela principal do osciloscópio digital de áudio em tempo real."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        fft_size: int = DEFAULT_FFT_SIZE,
        auto_start_audio: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Osciloscópio Digital & Analisador FFT em Tempo Real (Microfone)")
        self.resize(1280, 740)
        self.setStyleSheet(
            """
            QMainWindow, QWidget#central {
                background-color: #F2F5FA;
                color: #1A2332;
            }
            QWidget#central QLabel, QWidget#central QCheckBox {
                color: #1A2332;
                font-size: 12px;
            }
            QComboBox, QPushButton {
                padding: 4px 10px;
                border: 1px solid #CBD5E1;
                border-radius: 4px;
                background-color: #FFFFFF;
                color: #1E293B;
                font-size: 12px;
            }
            QComboBox QAbstractItemView {
                background-color: #FFFFFF;
                color: #1E293B;
                selection-background-color: #0D4CD9;
                selection-color: #FFFFFF;
            }
            QComboBox:hover, QPushButton:hover {
                border-color: #64748B;
            }
            QPushButton#btnPause:checked {
                background-color: #D97706;
                color: #FFFFFF;
                border-color: #B45309;
                font-weight: bold;
            }
            QPushButton#btnSave {
                background-color: #2E8547;
                color: #FFFFFF;
                border-color: #226635;
                font-weight: bold;
            }
            QPushButton#btnSave:hover {
                background-color: #256F3A;
            }
            QFrame#telemetryPanel {
                background-color: #1A1F29;
                border: 1px solid #2D3748;
                border-radius: 6px;
            }
            """
        )

        self.sample_rate = int(sample_rate)
        self.fft_size = int(fft_size)
        self.sources: list[AudioSource] = []
        self.stream: Optional[AudioInputStream] = None

        self._last_frame_counter = -1
        self._samples: Optional[np.ndarray] = None
        self._trig: Optional[TriggerResult] = None
        self._per: Optional[PeriodResult] = None
        self._spec: Optional[SpectrumResult] = None
        self._pitch: Optional[HarmonicPitchResult] = None
        self._peak_hold_dbfs: Optional[np.ndarray] = None
        self._status_flash_text = ""

        self._build_ui()
        self._populate_sources()

        self._timer = QTimer(self)
        self._timer.setInterval(UI_REFRESH_MS)
        self._timer.timeout.connect(self._on_tick)

        if auto_start_audio:
            self._start_selected_source()
            self._timer.start()

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(10)

        # --- 1. BARRA SUPERIOR (FONTE DE ÁUDIO, FAIXA FFT, TAMANHO FFT, PEAK HOLD) ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        lbl_src = QLabel("Entrada de Áudio:")
        lbl_src.setStyleSheet("font-weight: 600;")
        self.cmb_source = QComboBox()
        self.cmb_source.setMinimumWidth(280)
        self.cmb_source.currentIndexChanged.connect(self._on_source_changed)

        self.btn_refresh_src = QPushButton("Atualizar")
        self.btn_refresh_src.clicked.connect(self._on_refresh_sources)

        lbl_fft_mode = QLabel("Faixa FFT:")
        lbl_fft_mode.setStyleSheet("font-weight: 600; margin-left: 8px;")
        self.cmb_fft_mode = QComboBox()
        for label, _, _, _ in FFT_VIEW_MODES:
            self.cmb_fft_mode.addItem(label)
        self.cmb_fft_mode.setCurrentIndex(1)  # 0 - 5 kHz por padrão
        self.cmb_fft_mode.currentIndexChanged.connect(self._redraw_current_frame)

        lbl_fft_size = QLabel("Bloco FFT:")
        lbl_fft_size.setStyleSheet("font-weight: 600; margin-left: 8px;")
        self.cmb_fft_size = QComboBox()
        for sz in (2048, 4096, 8192):
            self.cmb_fft_size.addItem(f"{sz} am.", sz)
        idx_sz = self.cmb_fft_size.findData(self.fft_size)
        self.cmb_fft_size.setCurrentIndex(idx_sz if idx_sz >= 0 else 1)
        self.cmb_fft_size.currentIndexChanged.connect(self._on_fft_size_changed)

        self.chk_peak_hold = QCheckBox("Peak Hold")
        self.chk_peak_hold.setStyleSheet("margin-left: 8px; font-weight: 600;")
        self.chk_peak_hold.toggled.connect(self._on_peak_hold_toggled)

        self.btn_reset_peak = QPushButton("Zerar Pico")
        self.btn_reset_peak.clicked.connect(self._reset_peak_hold)

        top_bar.addWidget(lbl_src)
        top_bar.addWidget(self.cmb_source, 1)
        top_bar.addWidget(self.btn_refresh_src)
        top_bar.addWidget(lbl_fft_mode)
        top_bar.addWidget(self.cmb_fft_mode)
        top_bar.addWidget(lbl_fft_size)
        top_bar.addWidget(self.cmb_fft_size)
        top_bar.addWidget(self.chk_peak_hold)
        top_bar.addWidget(self.btn_reset_peak)
        root.addLayout(top_bar)

        # --- 2. GRÁFICOS PRINCIPAIS (ONDA À ESQUERDA + FFT À DIREITA) ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.wave_plot = WaveformPlotWidget()
        self.fft_plot = SpectrumPlotWidget()
        splitter.addWidget(self.wave_plot)
        splitter.addWidget(self.fft_plot)
        splitter.setStretchFactor(0, 58)
        splitter.setStretchFactor(1, 42)
        root.addWidget(splitter, 1)

        # --- 3. PAINEL ESCURO DE TELEMETRIA DE ÁUDIO ---
        pnl = QFrame()
        pnl.setObjectName("telemetryPanel")
        pnl_layout = QVBoxLayout(pnl)
        pnl_layout.setContentsMargins(14, 8, 14, 10)
        pnl_layout.setSpacing(6)

        self.lbl_panel_title = QLabel(
            f"Telemetria de Áudio em Tempo Real (fs = {self.sample_rate} Hz | Afinação A4 = 440 Hz)"
        )
        self.lbl_panel_title.setStyleSheet("color: #E2E8F0; font-weight: bold; font-size: 12px;")
        pnl_layout.addWidget(self.lbl_panel_title)

        cols = QHBoxLayout()
        cols.setSpacing(20)
        mono = QFont("Monospace", 10)
        mono.setStyleHint(QFont.StyleHint.TypeWriter)

        self.txt_left = QLabel("Aguardando sinal do microfone...")
        self.txt_left.setFont(mono)
        self.txt_left.setStyleSheet("color: #59FF8C;")
        self.txt_left.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

        self.txt_right = QLabel("")
        self.txt_right.setFont(mono)
        self.txt_right.setStyleSheet("color: #73E6FF;")
        self.txt_right.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

        cols.addWidget(self.txt_left, 1)
        cols.addWidget(self.txt_right, 1)
        pnl_layout.addLayout(cols)
        root.addWidget(pnl)

        # --- 4. CONTROLES INFERIORES (ZOOM, PAN, PAUSAR, CAPTURAR E SALVAR) ---
        bottom = QHBoxLayout()
        bottom.setSpacing(10)

        lbl_win = QLabel("Janela (Zoom):")
        lbl_win.setStyleSheet("font-weight: 600;")
        self.sld_win = QSlider(Qt.Orientation.Horizontal)
        self.sld_win.setRange(64, self.fft_size)
        self.sld_win.setValue(min(1536, self.fft_size))
        self.sld_win.setMinimumWidth(160)
        self.sld_win.valueChanged.connect(self._on_sliders_changed)

        self.lbl_win_val = QLabel("")
        self.lbl_win_val.setMinimumWidth(78)

        lbl_pan = QLabel("Pan/Scroll:")
        lbl_pan.setStyleSheet("font-weight: 600;")
        self.sld_pan = QSlider(Qt.Orientation.Horizontal)
        self.sld_pan.setRange(0, max(1, self.fft_size - 1536))
        self.sld_pan.setValue(0)
        self.sld_pan.setMinimumWidth(160)
        self.sld_pan.valueChanged.connect(self._on_sliders_changed)

        self.btn_pause = QPushButton("PAUSAR / CONTINUAR")
        self.btn_pause.setObjectName("btnPause")
        self.btn_pause.setCheckable(True)
        self.btn_pause.setMinimumHeight(34)
        self.btn_pause.setMinimumWidth(165)
        self.btn_pause.toggled.connect(self._on_pause_toggled)

        self.btn_save = QPushButton("CAPTURAR E SALVAR")
        self.btn_save.setObjectName("btnSave")
        self.btn_save.setMinimumHeight(34)
        self.btn_save.setMinimumWidth(165)
        self.btn_save.clicked.connect(self._on_save_clicked)

        bottom.addWidget(lbl_win)
        bottom.addWidget(self.sld_win, 1)
        bottom.addWidget(self.lbl_win_val)
        bottom.addWidget(lbl_pan)
        bottom.addWidget(self.sld_pan, 1)
        bottom.addWidget(self.btn_pause)
        bottom.addWidget(self.btn_save)
        root.addLayout(bottom)

        self._update_zoom_label()

    def _populate_sources(self) -> None:
        self.cmb_source.blockSignals(True)
        self.cmb_source.clear()
        self.sources = list_audio_inputs()
        if not self.sources:
            self.cmb_source.addItem("Nenhuma entrada de áudio detectada")
        else:
            for src in self.sources:
                self.cmb_source.addItem(src.label)
        self.cmb_source.blockSignals(False)

    def _stop_stream(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream = None

    def _start_selected_source(self) -> None:
        self._stop_stream()
        idx = self.cmb_source.currentIndex()
        if idx < 0 or idx >= len(self.sources):
            self.txt_left.setText("Nenhuma entrada de áudio disponível.\nVerifique se PipeWire/PulseAudio está ativo.")
            return

        src = self.sources[idx]
        try:
            self.stream = AudioInputStream(
                source=src,
                sample_rate=self.sample_rate,
                buffer_size=max(8192, self.fft_size),
                chunk_size=DEFAULT_CHUNK_SIZE,
            )
            self.stream.start()
            self._last_frame_counter = -1
            self._peak_hold_dbfs = None
        except Exception as exc:
            self.stream = None
            self.txt_left.setText(f"Erro ao abrir entrada de áudio:\n{exc}")

    def _on_refresh_sources(self) -> None:
        was_paused = self.btn_pause.isChecked()
        self._populate_sources()
        if not was_paused:
            self._start_selected_source()

    def _on_source_changed(self, _index: int) -> None:
        if not self.btn_pause.isChecked():
            self._start_selected_source()

    def _on_fft_size_changed(self, _index: int) -> None:
        new_size = int(self.cmb_fft_size.currentData() or DEFAULT_FFT_SIZE)
        if new_size == self.fft_size:
            return
        self.fft_size = new_size
        self._peak_hold_dbfs = None

        cur_win = min(self.sld_win.value(), self.fft_size)
        self.sld_win.blockSignals(True)
        self.sld_win.setRange(64, self.fft_size)
        self.sld_win.setValue(max(64, cur_win))
        self.sld_win.blockSignals(False)
        self._update_zoom_label()

        if not self.btn_pause.isChecked() and self.stream is not None:
            self._start_selected_source()

    def _on_peak_hold_toggled(self, checked: bool) -> None:
        if not checked:
            self._peak_hold_dbfs = None
        self._redraw_current_frame()

    def _reset_peak_hold(self) -> None:
        self._peak_hold_dbfs = None
        self._redraw_current_frame()

    def _on_pause_toggled(self, paused: bool) -> None:
        if paused:
            self._stop_stream()
            self.btn_pause.setText("PAUSADO (CLIQUE P/ CONTINUAR)")
        else:
            self.btn_pause.setText("PAUSAR / CONTINUAR")
            self._start_selected_source()

    def _on_sliders_changed(self) -> None:
        self._update_zoom_label()
        self._redraw_current_frame()

    def _update_zoom_label(self) -> None:
        win_ms = (self.sld_win.value() / self.sample_rate) * 1e3
        self.lbl_win_val.setText(f"{win_ms:.1f} ms")

    def _on_tick(self) -> None:
        if self.btn_pause.isChecked() or self.stream is None:
            return

        if self.stream.last_error:
            self.txt_left.setText(f"Erro na captura de áudio:\n{self.stream.last_error}")
            return

        if self.stream.total_samples < min(1024, self.fft_size):
            return

        samples, counter = self.stream.get_latest(self.fft_size)
        if counter == self._last_frame_counter or samples.size < 64:
            return

        self._last_frame_counter = counter
        self.process_frame(samples)

    def process_frame(self, samples: np.ndarray) -> None:
        """Executa trigger, período, FFT, pitch harmônico e métricas sobre um bloco e atualiza a UI."""
        self._samples = np.asarray(samples, dtype=np.float64).ravel()
        self._trig = detect_signal_trigger(self._samples)
        self._per = estimate_signal_period(self._samples, self.sample_rate, self._trig)
        self._spec = compute_oscilloscope_spectrum(self._samples, self.sample_rate)
        self._pitch = estimate_harmonic_pitch(self._samples, self.sample_rate)

        if self.chk_peak_hold.isChecked():
            if self._peak_hold_dbfs is None or self._peak_hold_dbfs.size != self._spec.mag_dbfs.size:
                self._peak_hold_dbfs = self._spec.mag_dbfs.copy()
            else:
                self._peak_hold_dbfs = np.maximum(self._peak_hold_dbfs, self._spec.mag_dbfs)

        self._redraw_current_frame()
        self._update_telemetry()

    def _redraw_current_frame(self) -> None:
        if self._samples is None or self._trig is None or self._per is None or self._spec is None:
            return

        valid_len = max(2, self._per.y_plot.size)
        win_len = max(64, min(self.sld_win.value(), valid_len))
        max_pan = max(0, valid_len - win_len)
        pan_start = min(self.sld_pan.value(), max_pan)

        self.sld_pan.blockSignals(True)
        self.sld_pan.setRange(0, max(1, max_pan))
        if self.sld_pan.value() > max_pan:
            self.sld_pan.setValue(pan_start)
        self.sld_pan.blockSignals(False)

        x_min_ms = (pan_start / self.sample_rate) * 1e3
        x_max_ms = ((pan_start + win_len) / self.sample_rate) * 1e3
        metrics = compute_audio_metrics(self._samples, self.sample_rate)

        self.wave_plot.set_data(
            t_ms=self._per.t_plot_ms,
            y=self._per.y_plot,
            x_min_ms=x_min_ms,
            x_max_ms=x_max_ms,
            trig_level=self._trig.trig_level,
            is_clipping=metrics.is_clipping,
        )

        mode_idx = max(0, min(self.cmb_fft_mode.currentIndex(), len(FFT_VIEW_MODES) - 1))
        _, f_min, f_max_mode, is_log = FFT_VIEW_MODES[mode_idx]
        f_max = min(f_max_mode, self.sample_rate / 2.0)

        peak_label = ""
        if math.isfinite(self._spec.peak_frequency) and self._spec.peak_dbfs > -95.0:
            peak_label = f"Pico: {self._spec.peak_frequency:.1f} Hz"

        fundamental_freq = float("nan")
        note_label = ""
        harmonic_freqs = None
        harmonic_dbfs = None
        if self._pitch is not None and self._pitch.valid:
            fundamental_freq = self._pitch.fundamental_hz
            note = frequency_to_musical_note(fundamental_freq)
            harmonic_freqs = self._pitch.harmonic_freqs
            harmonic_dbfs = self._pitch.harmonic_dbfs
            if note.valid:
                note_label = f"{note.note_name} ({note.cents:+d}c) · {fundamental_freq:.1f} Hz"
            else:
                note_label = f"f0: {fundamental_freq:.1f} Hz"

        self.fft_plot.set_data(
            freqs=self._spec.freq_axis,
            mag_dbfs=self._spec.mag_dbfs,
            f_min=f_min,
            f_max=f_max,
            log_scale=is_log,
            peak_freq=self._spec.peak_frequency,
            peak_dbfs=self._spec.peak_dbfs,
            peak_label=peak_label,
            peak_hold_dbfs=self._peak_hold_dbfs if self.chk_peak_hold.isChecked() else None,
            fundamental_freq=fundamental_freq,
            note_label=note_label,
            harmonic_freqs=harmonic_freqs,
            harmonic_dbfs=harmonic_dbfs,
        )

    def _update_telemetry(self) -> None:
        if self._samples is None or self._trig is None or self._per is None or self._spec is None:
            return

        metrics = compute_audio_metrics(self._samples, self.sample_rate)
        df_hz = self.sample_rate / max(1, self._samples.size)

        if self._pitch is not None and self._pitch.valid:
            note = frequency_to_musical_note(self._pitch.fundamental_hz)
            harm_tag = (
                f"{self._pitch.harmonic_count} harm."
                if self._pitch.harmonic_count > 1
                else "1 pico"
            )
            note_line = (
                f"{note.formatted:17s} | f0 = {self._pitch.fundamental_hz:7.2f} Hz ({harm_tag})"
            )
        else:
            note_line = "sem nota tonal / silêncio"

        if math.isfinite(self._spec.peak_frequency) and self._spec.peak_dbfs > -95.0:
            peak_txt = f"{self._spec.peak_frequency:7.2f} Hz ({self._spec.peak_dbfs:+.1f} dBFS)"
        else:
            peak_txt = "silêncio"

        if self._per.is_periodic:
            acf_txt = f"{self._per.freq_hz:6.1f} Hz (T={self._per.period_sec * 1e3:.2f} ms)"
        else:
            acf_txt = "aperiódico"

        centroid_txt = (
            f"{self._spec.spectral_centroid_hz:.1f} Hz"
            if math.isfinite(self._spec.spectral_centroid_hz)
            else "---"
        )

        self.txt_left.setText(
            f"NOTA (HARMÔNICOS): {note_line}\n"
            f"PICO FFT / ACF   : {peak_txt} | ACF: {acf_txt}\n"
            f"TAXA / RESOLUÇÃO : fs = {self.sample_rate} Hz | N = {self._samples.size} (df = {df_hz:.2f} Hz)\n"
            f"TRIGGER / TIMBRE : {self._trig.trig_str} | Centróide: {centroid_txt}"
        )

        clip_txt = "ALERTA: CLIPPING!" if metrics.is_clipping else "OK (sem clipping)"
        src_label = self.stream.source.label if self.stream is not None else self.cmb_source.currentText()
        if len(src_label) > 46:
            src_label = src_label[:43] + "..."

        status_line = f"SALVO EM         : {self._status_flash_text}" if self._status_flash_text else f"ENTRADA ATIVA    : {src_label}"

        self.txt_right.setText(
            f"NÍVEL RMS / PICO : RMS = {metrics.rms_dbfs:6.1f} dBFS | Pico = {metrics.peak_dbfs:6.1f} dBFS\n"
            f"CREST / EXCURSÃO : Crest = {metrics.crest_factor_db:4.1f} dB | Vpp = {metrics.vpp:.3f} | DC = {metrics.dc_offset:+.4f}\n"
            f"ZCR / CLIPPING   : ZCR = {metrics.zcr_hz:6.1f} Hz | {clip_txt}\n"
            f"{status_line}"
        )

    def _on_save_clicked(self) -> None:
        if self._samples is None or self._samples.size == 0:
            return

        src_label = self.stream.source.label if self.stream is not None else self.cmb_source.currentText()
        saved = save_audio_capture(
            self._samples,
            self.sample_rate,
            data_dir=DATA_DIR,
            source_label=src_label,
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stem = saved["wav"].stem
        png_path = OUTPUT_DIR / f"{stem}_osc.png"
        self.grab().save(str(png_path), "PNG")

        print(f"Captura salva: {saved['wav']}")
        if "mat" in saved:
            print(f"Dados MAT salvos: {saved['mat']}")
        elif "npz" in saved:
            print(f"Dados NPZ salvos: {saved['npz']}")
        print(f"Tela do osciloscópio salva em: {png_path}")

        self._status_flash_text = f"data/{saved['wav'].name} + outputs/{png_path.name}"
        self._update_telemetry()
        QTimer.singleShot(4000, self._clear_status_flash)

    def _clear_status_flash(self) -> None:
        self._status_flash_text = ""
        self._update_telemetry()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self._stop_stream()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    # Permite encerrar limpo com Ctrl+C no terminal
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    sig_timer = QTimer()
    sig_timer.start(200)
    sig_timer.timeout.connect(lambda: None)

    window = MicOscilloscopeWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
