#!/usr/bin/env python3
"""SOUND_OSCILLOSCOPE (Mini / FFT-Only) - Forma de Onda & Analisador FFT em Tempo Real.

Versão enxuta e leve em Python + PySide6 + NumPy:
  - Forma de onda no tempo (alinhada por trigger automático)
  - Espectro de magnitude FFT (dBFS) em escala linear ou logarítmica
  - Detecção opcional de pico dominante FFT (interpolação parabólica sub-bin)
  - Telemetria básica (Pico FFT, RMS/Pico dBFS, Vpp, Trigger e Clipping)
  - Gerenciamento de entrada de áudio (Microfone, Monitor do Sistema, dispositivos)
  - Opções de desempenho (FPS, Antialiasing, Quantidade de Amostras) via flags CLI
"""

from __future__ import annotations

import argparse
import math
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
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from src.audio import AudioInputStream, AudioSource, list_audio_inputs
from src.metrics import AudioMetrics, compute_audio_metrics
from src.spectral import SpectrumResult, compute_oscilloscope_spectrum
from src.triggering import TriggerResult, detect_signal_trigger
from src.ui import SpectrumPlotWidget, WaveformPlotWidget


DEFAULT_SAMPLE_RATE = 44100
DEFAULT_SAMPLES = 2048
DEFAULT_FPS = 30
DEFAULT_ANTIALIASING = False

FFT_VIEW_MODES: list[tuple[str, float, float, bool]] = [
    ("0 - 2 kHz", 0.0, 2000.0, False),
    ("0 - 5 kHz", 0.0, 5000.0, False),
    ("0 - 10 kHz", 0.0, 10000.0, False),
    ("0 - Nyquist", 0.0, DEFAULT_SAMPLE_RATE / 2.0, False),
    ("Log (20 Hz - 20 kHz)", 20.0, 20000.0, True),
]


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(val)))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sound Analyzer Mini — Forma de Onda e Espectro FFT em Tempo Real."
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help=f"Taxa alvo de atualização da interface em FPS (5 a 240, padrão: {DEFAULT_FPS}).",
    )
    parser.add_argument(
        "--samples",
        "--fft-size",
        dest="samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help=f"Quantidade de amostras por bloco FFT/Onda (256 a 32768, padrão: {DEFAULT_SAMPLES}).",
    )
    parser.add_argument(
        "--antialiasing",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ANTIALIASING,
        help="Ativa ou desativa antialiasing nos gráficos (padrão: --no-antialiasing).",
    )
    parser.add_argument(
        "--rate",
        "--sample-rate",
        dest="rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help=f"Taxa de amostragem em Hz (padrão: {DEFAULT_SAMPLE_RATE}).",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="Índice da fonte de entrada inicial (veja --list-devices, padrão: 0).",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Lista as entradas de áudio disponíveis (microfone, monitor, etc.) e encerra.",
    )
    parser.add_argument(
        "--no-peak",
        action="store_true",
        help="Inicia com a detecção de pico FFT desativada (pode ser alternada na interface).",
    )
    return parser


class MiniSoundAnalyzerWindow(QMainWindow):
    """Janela compacta em miniatura para Forma de Onda, FFT e Telemetria Básica."""

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        sample_count: int = DEFAULT_SAMPLES,
        fps: int = DEFAULT_FPS,
        antialiasing: bool = DEFAULT_ANTIALIASING,
        device_index: int = 0,
        detect_peak: bool = True,
        auto_start_audio: bool = True,
    ) -> None:
        super().__init__()
        self.sample_rate = _clamp_int(sample_rate, 8000, 192000)
        self.sample_count = _clamp_int(sample_count, 256, 32768)
        self.fps = _clamp_int(fps, 5, 240)
        self.antialiasing = bool(antialiasing)
        self._initial_device_index = max(0, int(device_index))
        self._initial_detect_peak = bool(detect_peak)

        # Tamanho de chunk adaptado ao FPS para entrega contínua sem travamentos
        ideal_chunk = int(round(self.sample_rate / max(self.fps, 15)))
        self._chunk_size = _clamp_int(ideal_chunk, 256, min(1024, max(256, self.sample_count // 2)))

        self.sources: list[AudioSource] = []
        self.stream: Optional[AudioInputStream] = None
        self._last_frame_counter = -1

        self._samples: Optional[np.ndarray] = None
        self._trig: Optional[TriggerResult] = None
        self._spec: Optional[SpectrumResult] = None
        self._metrics: Optional[AudioMetrics] = None

        self.setWindowTitle("Sound Analyzer Mini — Onda & FFT")
        self.setMinimumSize(340, 360)
        self.resize(740, 520)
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
                padding: 3px 8px;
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
            QLabel#cfgBadge {
                background-color: #E2E8F0;
                color: #334155;
                border-radius: 4px;
                padding: 2px 6px;
                font-size: 11px;
                font-weight: 600;
            }
            QFrame#telemetryPanel {
                background-color: #1A1F29;
                border: 1px solid #2D3748;
                border-radius: 5px;
            }
            QSplitter::handle {
                background-color: #D0D7E2;
                height: 4px;
            }
            QSplitter::handle:hover {
                background-color: #94A3B8;
            }
            """
        )

        self._timer = QTimer(self)
        self._timer.setInterval(max(4, int(round(1000.0 / self.fps))))
        self._timer.timeout.connect(self._on_tick)

        self._build_ui()
        self._populate_sources(preferred_index=self._initial_device_index)

        if auto_start_audio:
            self._start_selected_source()
            self._timer.start()

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("central")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # --- Linha 1: Gerenciamento de Entrada (Mic / Monitor / Dispositivos) ---
        row_input = QHBoxLayout()
        row_input.setSpacing(6)

        lbl_src = QLabel("Entrada:")
        lbl_src.setStyleSheet("font-weight: 600;")

        self.cmb_source = QComboBox()
        self.cmb_source.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_source.setMinimumContentsLength(10)
        self.cmb_source.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cmb_source.currentIndexChanged.connect(self._on_source_changed)

        self.btn_refresh = QPushButton("Atualizar")
        self.btn_refresh.setToolTip("Recarrega microfones, monitores do sistema e dispositivos")
        self.btn_refresh.clicked.connect(self._on_refresh_sources)

        self.btn_pause = QPushButton("Pausar")
        self.btn_pause.setObjectName("btnPause")
        self.btn_pause.setCheckable(True)
        self.btn_pause.toggled.connect(self._on_pause_toggled)

        row_input.addWidget(lbl_src)
        row_input.addWidget(self.cmb_source, 1)
        row_input.addWidget(self.btn_refresh)
        row_input.addWidget(self.btn_pause)
        root.addLayout(row_input)

        # --- Linha 2: Faixa FFT, Detectar Pico e Resumo das Flags ---
        row_opts = QHBoxLayout()
        row_opts.setSpacing(8)

        lbl_fft = QLabel("Faixa FFT:")
        lbl_fft.setStyleSheet("font-weight: 600;")

        self.cmb_fft_mode = QComboBox()
        nyq_khz = self.sample_rate / 2000.0
        for idx, (label, _fmin, _fmax, _log) in enumerate(FFT_VIEW_MODES):
            text = f"0 - Nyquist ({nyq_khz:.1f} kHz)" if idx == 3 else label
            self.cmb_fft_mode.addItem(text)
        self.cmb_fft_mode.setCurrentIndex(1)  # 0 - 5 kHz padrão
        self.cmb_fft_mode.currentIndexChanged.connect(self._redraw_current_frame)

        self.chk_detect_peak = QCheckBox("Detectar Pico")
        self.chk_detect_peak.setChecked(self._initial_detect_peak)
        self.chk_detect_peak.setToolTip("Ativa/desativa a detecção e marcação do pico dominante na FFT")
        self.chk_detect_peak.toggled.connect(self._on_peak_toggled)

        aa_txt = "AA On" if self.antialiasing else "AA Off"
        self.lbl_cfg_badge = QLabel(f"{self.fps} FPS · {self.sample_count} am. · {aa_txt}")
        self.lbl_cfg_badge.setObjectName("cfgBadge")
        self.lbl_cfg_badge.setToolTip("Configurações definidas por flags de linha de comando")

        row_opts.addWidget(lbl_fft)
        row_opts.addWidget(self.cmb_fft_mode)
        row_opts.addWidget(self.chk_detect_peak)
        row_opts.addStretch(1)
        row_opts.addWidget(self.lbl_cfg_badge)
        root.addLayout(row_opts)

        # --- Área Principal: Forma de Onda + Espectro FFT ---
        self.wave_plot = WaveformPlotWidget(antialiasing=self.antialiasing)
        self.fft_plot = SpectrumPlotWidget(antialiasing=self.antialiasing)

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.wave_plot)
        self.splitter.addWidget(self.fft_plot)
        self.splitter.setStretchFactor(0, 45)
        self.splitter.setStretchFactor(1, 55)
        root.addWidget(self.splitter, 1)

        # --- Telemetria Básica (Compacta) ---
        self.telemetry_panel = QFrame()
        self.telemetry_panel.setObjectName("telemetryPanel")
        tel_layout = QVBoxLayout(self.telemetry_panel)
        tel_layout.setContentsMargins(10, 6, 10, 6)
        tel_layout.setSpacing(2)

        mono = QFont("Monospace", 9)
        mono.setStyleHint(QFont.StyleHint.TypeWriter)

        self.lbl_tel_fft = QLabel("PICO FFT: aguardando sinal...")
        self.lbl_tel_fft.setFont(mono)
        self.lbl_tel_fft.setWordWrap(True)
        self.lbl_tel_fft.setMinimumWidth(0)
        self.lbl_tel_fft.setStyleSheet("color: #59FF8C;")

        self.lbl_tel_level = QLabel("RMS: --- dBFS  |  Pico: --- dBFS  |  Vpp: ---  |  Status: ---")
        self.lbl_tel_level.setFont(mono)
        self.lbl_tel_level.setWordWrap(True)
        self.lbl_tel_level.setMinimumWidth(0)
        self.lbl_tel_level.setStyleSheet("color: #73E6FF;")

        tel_layout.addWidget(self.lbl_tel_fft)
        tel_layout.addWidget(self.lbl_tel_level)
        root.addWidget(self.telemetry_panel)

    def _populate_sources(
        self,
        *,
        preferred_device: Optional[tuple[str, str | int]] = None,
        preferred_index: int = 0,
    ) -> None:
        self.sources = list_audio_inputs()
        self.cmb_source.blockSignals(True)
        self.cmb_source.clear()
        if not self.sources:
            self.cmb_source.addItem("Nenhuma entrada de áudio disponível")
        else:
            for src in self.sources:
                self.cmb_source.addItem(src.label)

            selected = min(max(0, preferred_index), len(self.sources) - 1)
            if preferred_device is not None:
                for idx, src in enumerate(self.sources):
                    if (src.backend, src.device) == preferred_device:
                        selected = idx
                        break
            self.cmb_source.setCurrentIndex(selected)
        self.cmb_source.blockSignals(False)

    def _stop_stream(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop()
            finally:
                self.stream = None

    def _start_selected_source(self) -> None:
        self._stop_stream()
        if not self.sources:
            self.lbl_tel_fft.setText("Nenhuma entrada de áudio encontrada.")
            return

        idx = _clamp_int(self.cmb_source.currentIndex(), 0, len(self.sources) - 1)
        source = self.sources[idx]
        try:
            self.stream = AudioInputStream(
                source=source,
                sample_rate=self.sample_rate,
                buffer_size=max(self.sample_count, 2048),
                chunk_size=self._chunk_size,
            )
            self.stream.start()
            self._last_frame_counter = -1
        except Exception as exc:
            self.stream = None
            self.lbl_tel_fft.setText(f"Erro ao abrir entrada: {exc}")

    def _on_source_changed(self, _idx: int) -> None:
        if self._timer.isActive():
            self._start_selected_source()

    def _on_refresh_sources(self) -> None:
        current_key = (
            (self.stream.source.backend, self.stream.source.device)
            if self.stream is not None
            else None
        )
        was_running = self._timer.isActive()
        self._populate_sources(preferred_device=current_key)
        if was_running:
            self._start_selected_source()

    def _on_pause_toggled(self, paused: bool) -> None:
        self.btn_pause.setText("Continuar" if paused else "Pausar")

    def _on_peak_toggled(self, _checked: bool) -> None:
        if self._samples is not None and self._samples.size > 0:
            self._spec = compute_oscilloscope_spectrum(
                self._samples,
                self.sample_rate,
                detect_peak=self.chk_detect_peak.isChecked(),
            )
            self._redraw_current_frame()
            self._update_telemetry()

    def _on_tick(self) -> None:
        if self.btn_pause.isChecked() or self.stream is None:
            return

        if self.stream.last_error:
            self.lbl_tel_fft.setText(f"Erro na captura: {self.stream.last_error}")
            return

        if self.stream.total_samples < min(512, self.sample_count):
            return

        samples, counter = self.stream.get_latest(self.sample_count)
        if counter == self._last_frame_counter or samples.size < 64:
            return

        self._last_frame_counter = counter
        self.process_frame(samples)

    def process_frame(self, samples: np.ndarray) -> None:
        """Executa trigger, FFT (+ pico opcional) e telemetria básica sobre um bloco."""
        arr = np.asarray(samples, dtype=np.float64).ravel()
        self._samples = arr
        self._trig = detect_signal_trigger(arr)
        self._spec = compute_oscilloscope_spectrum(
            arr,
            self.sample_rate,
            detect_peak=self.chk_detect_peak.isChecked(),
        )
        self._metrics = compute_audio_metrics(arr)

        self._redraw_current_frame()
        self._update_telemetry()

    def _redraw_current_frame(self) -> None:
        if self._samples is None or self._spec is None or self._trig is None:
            return

        metrics = self._metrics or compute_audio_metrics(self._samples)

        # Forma de onda alinhada pelo trigger com janela fixa (mantém cache QPixmap)
        y_plot = self._samples[self._trig.trig_idx :]
        t_ms = (np.arange(y_plot.size, dtype=np.float64) / self.sample_rate) * 1e3
        win_samples = max(64, self._samples.size // 2)
        x_max_ms = (win_samples / self.sample_rate) * 1e3
        self.wave_plot.set_data(
            t_ms=t_ms,
            y=y_plot,
            x_min_ms=0.0,
            x_max_ms=x_max_ms,
            trig_level=self._trig.trig_level,
            is_clipping=metrics.is_clipping,
        )

        # Espectro FFT + marcador de pico opcional
        mode_idx = _clamp_int(self.cmb_fft_mode.currentIndex(), 0, len(FFT_VIEW_MODES) - 1)
        _, f_min, f_max_mode, is_log = FFT_VIEW_MODES[mode_idx]
        nyquist = self.sample_rate / 2.0
        f_max = nyquist if mode_idx == 3 else min(f_max_mode, nyquist)

        show_peak = self.chk_detect_peak.isChecked()
        peak_label = ""
        if (
            show_peak
            and math.isfinite(self._spec.peak_frequency)
            and math.isfinite(self._spec.peak_dbfs)
            and self._spec.peak_dbfs > -95.0
        ):
            peak_label = f"{self._spec.peak_frequency:.1f} Hz ({self._spec.peak_dbfs:+.1f} dBFS)"

        self.fft_plot.set_data(
            freqs=self._spec.freq_axis,
            mag_dbfs=self._spec.mag_dbfs,
            f_min=f_min,
            f_max=f_max,
            log_scale=is_log,
            peak_freq=self._spec.peak_frequency,
            peak_dbfs=self._spec.peak_dbfs,
            peak_label=peak_label,
            show_peak=show_peak,
        )

    def _update_telemetry(self) -> None:
        if self._samples is None or self._spec is None or self._trig is None:
            return

        metrics = self._metrics or compute_audio_metrics(self._samples)
        df_hz = self.sample_rate / max(1, self._samples.size)

        if not self.chk_detect_peak.isChecked():
            peak_txt = "desativado"
        elif math.isfinite(self._spec.peak_frequency) and self._spec.peak_dbfs > -95.0:
            peak_txt = f"{self._spec.peak_frequency:.1f} Hz ({self._spec.peak_dbfs:+.1f} dBFS)"
        else:
            peak_txt = "silêncio"

        self.lbl_tel_fft.setText(
            f"PICO FFT: {peak_txt}  |  fs={self.sample_rate} Hz · N={self._samples.size} (df={df_hz:.2f} Hz)"
        )

        clip_txt = "CLIPPING!" if metrics.is_clipping else "OK"
        self.lbl_tel_level.setStyleSheet(
            "color: #FF6B6B; font-weight: bold;" if metrics.is_clipping else "color: #73E6FF;"
        )
        self.lbl_tel_level.setText(
            f"RMS: {metrics.rms_dbfs:+.1f} dBFS  |  Pico: {metrics.peak_dbfs:+.1f} dBFS  |  "
            f"Vpp: {metrics.vpp:.3f}  |  Trigger: {self._trig.trig_str}  |  Clip: {clip_txt}"
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self._stop_stream()
        super().closeEvent(event)


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_arg_parser()
    args, qt_args = parser.parse_known_args(argv)

    if args.list_devices:
        sources = list_audio_inputs()
        if not sources:
            print("Nenhuma entrada de áudio encontrada.")
            return
        for idx, src in enumerate(sources):
            print(f"[{idx}] {src.label}  (backend={src.backend}, device={src.device})")
        return

    app = QApplication([sys.argv[0], *qt_args])
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    sig_timer = QTimer()
    sig_timer.start(200)
    sig_timer.timeout.connect(lambda: None)

    window = MiniSoundAnalyzerWindow(
        sample_rate=args.rate,
        sample_count=args.samples,
        fps=args.fps,
        antialiasing=args.antialiasing,
        device_index=args.device_index,
        detect_peak=not args.no_peak,
        auto_start_audio=True,
    )
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
