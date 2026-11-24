#!/usr/bin/env python3
"""SOUND_OSCILLOSCOPE - Osciloscópio Digital e Analisador FFT de Áudio em Tempo Real.

Portado e adaptado de `uart_oscilloscope.m` (pbl2-pds/tools/octave) para análise
em tempo real da entrada de áudio (microfone, monitor do sistema ou arquivo de mídia)
em Python + Qt6:
  1. Forma de onda no tempo alinhada por Trigger Auto (com Zoom e Pan)
  2. Espectro de Magnitude via FFT (dBFS) em escala linear ou logarítmica + Peak Hold
  3. Detecção de nota monofônica por harmônicas e detecção opcional de acordes (polifonia)
  4. Painel de telemetria de áudio: Pico FFT, Nota Musical (cents), Acordes, Fundamental (ACF),
     RMS/Pico dBFS, Crest Factor, ZCR, Centróide Espectral e detecção de Clipping
  5. Captura e salvamento imediato em data/ (.wav + .mat) e outputs/ (_osc.png)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import signal
import sys
import time
from typing import Optional
import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink

    _HAS_QT_MULTIMEDIA = True
except Exception:
    QAudioOutput = None  # type: ignore[assignment]
    QMediaPlayer = None  # type: ignore[assignment]
    QVideoSink = None  # type: ignore[assignment]
    _HAS_QT_MULTIMEDIA = False

from sound_capture import save_audio_capture
from src.analysis import (
    PERFORMANCE_PROFILES,
    PROFILE_ORDER,
    AnalysisConfig,
    PerformanceProfile,
    analyze_audio_frame,
)
from src.audio import (
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_MEDIA_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    AudioFilePlayer,
    AudioInputStream,
    AudioSource,
    LoadedAudio,
    format_timestamp,
    list_audio_inputs,
    load_audio_file,
)
from src.metrics import AudioMetrics, compute_audio_metrics, frequency_to_musical_note
from src.spectral import (
    ChordResult,
    HarmonicPitchResult,
    SpectrumResult,
    estimate_chord_notes,
    estimate_harmonic_pitch,
)
from src.triggering import PeriodResult, TriggerResult
from src.ui import SpectrumPlotWidget, VideoDockWidget, WaveformPlotWidget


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


class SoundOscilloscopeWindow(QMainWindow):
    """Janela principal do osciloscópio digital de áudio em tempo real."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        fft_size: Optional[int] = None,
        auto_start_audio: bool = True,
        profile: str = "full",
        fps: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Sound Analyzer — Osciloscópio Digital & Analisador FFT em Tempo Real")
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
            QWidget#central QCheckBox:disabled {
                color: #94A3B8;
            }
            QFrame#fftOptionsBar {
                background-color: #E9EFF7;
                border: 1px solid #CFD9E8;
                border-radius: 6px;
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
            QPushButton#btnOpenFile {
                background-color: #0D4CD9;
                color: #FFFFFF;
                border-color: #0A3BA8;
                font-weight: 600;
            }
            QPushButton#btnOpenFile:hover {
                background-color: #0B3FB8;
            }
            QFrame#playerBar {
                background-color: #E8EEF9;
                border: 1px solid #BFD0EC;
                border-radius: 6px;
            }
            QPushButton#btnPlayPause {
                background-color: #0D4CD9;
                color: #FFFFFF;
                border-color: #0A3BA8;
                font-weight: bold;
                min-width: 96px;
            }
            QPushButton#btnPlayPause:hover {
                background-color: #0B3FB8;
            }
            QFrame#videoMiniplayer {
                background-color: #020617;
                border: 1px solid #1E293B;
            }
            QPushButton#btnPip:checked {
                background-color: #0D4CD9;
                color: #FFFFFF;
                border-color: #0A3BA8;
                font-weight: bold;
            }
            QFrame#telemetryPanel {
                background-color: #1A1F29;
                border: 1px solid #2D3748;
                border-radius: 6px;
            }
            """
        )

        self.setAcceptDrops(True)

        self._profile: PerformanceProfile = PERFORMANCE_PROFILES.get(
            profile, PERFORMANCE_PROFILES["full"]
        )
        self._fps_override: Optional[int] = (
            max(5, min(60, int(fps))) if fps is not None else None
        )
        self._mic_sample_rate = int(sample_rate)
        self.sample_rate = int(sample_rate)
        self.fft_size = int(fft_size) if fft_size is not None else self._profile.fft_size
        self.sources: list[AudioSource] = []
        self.stream: Optional[AudioInputStream] = None
        self.player: Optional[AudioFilePlayer] = None
        self._loaded_audio: Optional[LoadedAudio] = None
        self._using_video_clock = False
        self._media_player = None
        self._audio_output = None
        self._video_sink = None
        self._qt_last_pos_ms = 0
        self._qt_last_pos_time = 0.0
        self._last_video_scrub_time = 0.0

        self._last_frame_counter = -1
        self._last_player_sample = -1
        self._frame_seq = 0
        self._is_scrubbing = False
        self._samples: Optional[np.ndarray] = None
        self._trig: Optional[TriggerResult] = None
        self._per: Optional[PeriodResult] = None
        self._spec: Optional[SpectrumResult] = None
        self._pitch: Optional[HarmonicPitchResult] = None
        self._chord: Optional[ChordResult] = None
        self._metrics: Optional[AudioMetrics] = None
        self._peak_hold_dbfs: Optional[np.ndarray] = None
        self._status_flash_text = ""

        self._timer = QTimer(self)
        self._timer.setInterval(UI_REFRESH_MS)
        self._timer.timeout.connect(self._on_tick)

        self._build_ui()
        self.apply_profile(self._profile.key, keep_fft_size=(fft_size is not None), reprocess=False)
        self._populate_sources()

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

        # --- 1. BARRA SUPERIOR (FONTE DE ÁUDIO, FAIXA FFT, TAMANHO FFT) ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        lbl_src = QLabel("Entrada de Áudio:")
        lbl_src.setStyleSheet("font-weight: 600;")
        self.cmb_source = QComboBox()
        self.cmb_source.setMinimumWidth(280)
        self.cmb_source.currentIndexChanged.connect(self._on_source_changed)

        self.btn_refresh_src = QPushButton("Atualizar")
        self.btn_refresh_src.clicked.connect(self._on_refresh_sources)

        self.btn_open_file = QPushButton("Abrir Áudio/Vídeo...")
        self.btn_open_file.setObjectName("btnOpenFile")
        self.btn_open_file.setToolTip(
            "Abre um arquivo de áudio (.wav, .mp3, .flac, .ogg, .m4a, .aac, .aiff, .opus...) "
            "ou vídeo (.mp4, .mkv, .webm, .mov, .avi...) para análise FFT em tempo real"
        )
        self.btn_open_file.clicked.connect(self._on_open_file_dialog)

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

        top_bar.addWidget(lbl_src)
        top_bar.addWidget(self.cmb_source, 1)
        top_bar.addWidget(self.btn_refresh_src)
        top_bar.addWidget(self.btn_open_file)
        top_bar.addWidget(lbl_fft_mode)
        top_bar.addWidget(self.cmb_fft_mode)
        top_bar.addWidget(lbl_fft_size)
        top_bar.addWidget(self.cmb_fft_size)
        root.addLayout(top_bar)

        # --- 1.2 BARRA DE OPÇÕES DO ESPECTRO FFT (PERFIL, PICO, NOTA, ACORDES, PEAK HOLD) ---
        fft_opts_frame = QFrame()
        fft_opts_frame.setObjectName("fftOptionsBar")
        fft_opts = QHBoxLayout(fft_opts_frame)
        fft_opts.setContentsMargins(10, 5, 10, 5)
        fft_opts.setSpacing(10)

        lbl_profile = QLabel("Modo:")
        lbl_profile.setStyleSheet("font-weight: 600;")
        self.cmb_profile = QComboBox()
        for key in PROFILE_ORDER:
            prof = PERFORMANCE_PROFILES[key]
            self.cmb_profile.addItem(prof.label, prof.key)
        self.cmb_profile.setToolTip(
            "Alterna o perfil de desempenho: 'Leve (Laptop)' usa 2048 amostras, 20 FPS e pula "
            "análises pesadas desativadas; 'Só FFT' oculta a forma de onda para máxima economia de CPU"
        )
        self.cmb_profile.currentIndexChanged.connect(self._on_profile_changed)

        lbl_fft_opts = QLabel("Marcações FFT:")
        lbl_fft_opts.setStyleSheet("font-weight: 600; margin-left: 6px;")

        self.chk_show_peak = QCheckBox("Mostrar Pico")
        self.chk_show_peak.setChecked(True)
        self.chk_show_peak.setToolTip("Exibe o marcador vermelho do pico dominante de frequência no gráfico FFT")
        self.chk_show_peak.toggled.connect(self._on_show_peak_toggled)

        self.chk_show_note = QCheckBox("Mostrar Nota")
        self.chk_show_note.setChecked(True)
        self.chk_show_note.setToolTip(
            "Exibe a linha da fundamental, harmônicos e nota musical monofônica no gráfico FFT"
        )
        self.chk_show_note.toggled.connect(self._on_show_note_toggled)

        self.chk_detect_chords = QCheckBox("Detectar Acordes (Polifônico)")
        self.chk_detect_chords.setChecked(False)
        self.chk_detect_chords.setStyleSheet("font-weight: 600;")
        self.chk_detect_chords.setToolTip(
            "Opcional: identifica múltiplas notas simultâneas (ex.: C4 + E4 + G4 (C)) no espectro "
            "e oculta automaticamente a marcação monofônica"
        )
        self.chk_detect_chords.toggled.connect(self._on_detect_chords_toggled)

        self.chk_peak_hold = QCheckBox("Peak Hold")
        self.chk_peak_hold.setStyleSheet("font-weight: 600;")
        self.chk_peak_hold.toggled.connect(self._on_peak_hold_toggled)

        self.btn_reset_peak = QPushButton("Zerar Pico")
        self.btn_reset_peak.clicked.connect(self._reset_peak_hold)

        fft_opts.addWidget(lbl_profile)
        fft_opts.addWidget(self.cmb_profile)
        fft_opts.addWidget(lbl_fft_opts)
        fft_opts.addWidget(self.chk_show_peak)
        fft_opts.addWidget(self.chk_show_note)
        fft_opts.addWidget(self.chk_detect_chords)
        fft_opts.addStretch(1)
        fft_opts.addWidget(self.chk_peak_hold)
        fft_opts.addWidget(self.btn_reset_peak)
        root.addWidget(fft_opts_frame)

        # --- 1.5 BARRA DO PLAYER DE ARQUIVO (.WAV / .MP3) ---
        self.player_bar = QFrame()
        self.player_bar.setObjectName("playerBar")
        p_layout = QHBoxLayout(self.player_bar)
        p_layout.setContentsMargins(10, 6, 10, 6)
        p_layout.setSpacing(8)

        self.btn_play_pause = QPushButton("▶ Tocar")
        self.btn_play_pause.setObjectName("btnPlayPause")
        self.btn_play_pause.clicked.connect(self._on_play_pause_clicked)

        self.btn_stop_file = QPushButton("⏹")
        self.btn_stop_file.setToolTip("Parar e voltar ao início")
        self.btn_stop_file.setFixedWidth(34)
        self.btn_stop_file.clicked.connect(self._on_stop_file_clicked)

        self.lbl_track_name = QLabel("")
        self.lbl_track_name.setStyleSheet("font-weight: 600; color: #1E293B;")
        self.lbl_track_name.setMaximumWidth(260)

        self.sld_seek = QSlider(Qt.Orientation.Horizontal)
        self.sld_seek.setRange(0, 10000)
        self.sld_seek.setValue(0)
        self.sld_seek.sliderPressed.connect(self._on_seek_pressed)
        self.sld_seek.sliderMoved.connect(self._on_seek_moved)
        self.sld_seek.sliderReleased.connect(self._on_seek_released)
        self.sld_seek.valueChanged.connect(self._on_seek_value_changed)

        mono_time = QFont("Monospace", 9)
        mono_time.setStyleHint(QFont.StyleHint.TypeWriter)
        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setFont(mono_time)
        self.lbl_time.setMinimumWidth(98)

        lbl_vol = QLabel("Vol:")
        lbl_vol.setStyleSheet("font-weight: 600; margin-left: 4px;")
        self.sld_volume = QSlider(Qt.Orientation.Horizontal)
        self.sld_volume.setRange(0, 100)
        self.sld_volume.setValue(85)
        self.sld_volume.setFixedWidth(84)
        self.sld_volume.valueChanged.connect(self._on_volume_changed)
        self.lbl_vol = QLabel("85%")
        self.lbl_vol.setMinimumWidth(34)

        self.chk_loop = QCheckBox("Loop")
        self.chk_loop.toggled.connect(self._on_loop_toggled)

        self.chk_show_video = QCheckBox("Vídeo")
        self.chk_show_video.setChecked(True)
        self.chk_show_video.setToolTip("Mostrar ou ocultar o miniplayer de vídeo")
        self.chk_show_video.toggled.connect(self._on_show_video_toggled)
        self.chk_show_video.setVisible(False)

        self.btn_pip = QPushButton("PiP")
        self.btn_pip.setObjectName("btnPip")
        self.btn_pip.setCheckable(True)
        self.btn_pip.setToolTip("Soltar vídeo em janela flutuante Picture-in-Picture (sempre no topo) ou acoplar de volta")
        self.btn_pip.clicked.connect(self._on_toolbar_pip_clicked)
        self.btn_pip.setVisible(False)

        self.btn_close_file = QPushButton("Voltar p/ Mic")
        self.btn_close_file.clicked.connect(lambda: self._exit_file_mode(restart_mic=True))

        p_layout.addWidget(self.btn_play_pause)
        p_layout.addWidget(self.btn_stop_file)
        p_layout.addWidget(self.lbl_track_name)
        p_layout.addWidget(self.sld_seek, 1)
        p_layout.addWidget(self.lbl_time)
        p_layout.addWidget(lbl_vol)
        p_layout.addWidget(self.sld_volume)
        p_layout.addWidget(self.lbl_vol)
        p_layout.addWidget(self.chk_loop)
        p_layout.addWidget(self.chk_show_video)
        p_layout.addWidget(self.btn_pip)
        p_layout.addWidget(self.btn_close_file)
        self.player_bar.setVisible(False)
        root.addWidget(self.player_bar)

        # --- 2. ÁREA DOS GRÁFICOS (SUB-QMAINWINDOW COM DOCK LIVRE + PiP PARA VÍDEO) ---
        self.plots_host = QMainWindow()
        self.plots_host.setWindowFlags(Qt.WindowType.Widget)
        self.plots_host.setDockNestingEnabled(True)
        self.plots_host.setStyleSheet("QMainWindow { background-color: transparent; }")

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.wave_plot = WaveformPlotWidget()
        self.fft_plot = SpectrumPlotWidget()
        self.main_splitter.addWidget(self.wave_plot)
        self.main_splitter.addWidget(self.fft_plot)
        self.main_splitter.setStretchFactor(0, 58)
        self.main_splitter.setStretchFactor(1, 42)
        self.plots_host.setCentralWidget(self.main_splitter)

        self.video_dock = VideoDockWidget(self.plots_host)
        self.video_dock.dock_area_requested.connect(self._dock_video_to)
        self.video_dock.pip_toggled.connect(self._on_dock_pip_changed)
        self.video_dock.hide_requested.connect(self._on_dock_hide_requested)
        self.plots_host.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.video_dock)
        self.video_dock.setVisible(False)

        if _HAS_QT_MULTIMEDIA:
            self._media_player = QMediaPlayer(self)
            self._audio_output = QAudioOutput(self)
            self._video_sink = QVideoSink(self)
            self._media_player.setAudioOutput(self._audio_output)
            self._media_player.setVideoSink(self._video_sink)
            self._video_sink.videoFrameChanged.connect(self.video_dock.frame_widget.on_video_frame)
            self._media_player.mediaStatusChanged.connect(self._on_media_status_changed)
            self._media_player.playbackStateChanged.connect(lambda _s: self._sync_player_buttons())
            self._media_player.errorOccurred.connect(self._on_media_error)

        root.addWidget(self.plots_host, 1)

        # --- 3. PAINEL ESCURO DE TELEMETRIA DE ÁUDIO ---
        pnl = QFrame()
        pnl.setObjectName("telemetryPanel")
        pnl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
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

        self.txt_left = QLabel("Aguardando sinal de áudio...\n\n\n")
        self.txt_left.setFont(mono)
        self.txt_left.setStyleSheet("color: #59FF8C;")
        self.txt_left.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.txt_left.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.txt_right = QLabel("\n\n\n")
        self.txt_right.setFont(mono)
        self.txt_right.setStyleSheet("color: #73E6FF;")
        self.txt_right.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.txt_right.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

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

        self._apply_sample_rate(self.sample_rate)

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

    def _close_player(self) -> None:
        if self.player is not None:
            self.player.close()
            self.player = None
        if self._media_player is not None:
            try:
                self._media_player.stop()
                self._media_player.setSource(QUrl())
            except Exception:
                pass
        self._using_video_clock = False
        self._loaded_audio = None
        self._qt_last_pos_ms = 0
        self._qt_last_pos_time = 0.0

    def _has_media_open(self) -> bool:
        return self._loaded_audio is not None

    def _is_media_playing(self) -> bool:
        if self._using_video_clock and self._media_player is not None:
            return self._media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if self.player is not None:
            return self.player.is_playing
        return False

    def _current_media_sample(self) -> int:
        if self._loaded_audio is None:
            return 0
        if self._using_video_clock and self._media_player is not None:
            qt_ms = int(self._media_player.position())
            now = time.monotonic()
            if self._is_media_playing():
                if qt_ms != self._qt_last_pos_ms or self._qt_last_pos_time <= 0.0:
                    self._qt_last_pos_ms = qt_ms
                    self._qt_last_pos_time = now
                    eff_ms = float(qt_ms)
                else:
                    # Interpolação limitada (<= 60 ms) entre atualizações do backend Qt
                    eff_ms = float(qt_ms) + min(60.0, (now - self._qt_last_pos_time) * 1000.0)
            else:
                self._qt_last_pos_ms = qt_ms
                self._qt_last_pos_time = now
                eff_ms = float(qt_ms)
            sample = int(round((eff_ms / 1000.0) * self._loaded_audio.sample_rate))
            return max(0, min(sample, self._loaded_audio.n_frames))
        if self.player is not None:
            return self.player.position_sample
        return 0

    def _current_media_sec(self) -> float:
        if self._loaded_audio is None:
            return 0.0
        return self._current_media_sample() / max(1, self._loaded_audio.sample_rate)

    def _media_play(self) -> None:
        if self._loaded_audio is None:
            return
        if self._using_video_clock and self._media_player is not None:
            end_margin = max(1, self._loaded_audio.sample_rate // 10)
            at_end = self._current_media_sample() >= max(0, self._loaded_audio.n_frames - end_margin)
            if at_end:
                self._media_player.setPosition(0)
                self._qt_last_pos_ms = 0
            self._qt_last_pos_time = time.monotonic()
            self._media_player.play()
        elif self.player is not None:
            if self.player.finished or self.player.position_sample >= self.player.n_frames:
                self.player.seek_sample(0)
            self.player.play()
        if not self._timer.isActive():
            self._timer.start()

    def _media_pause(self) -> None:
        if self._using_video_clock and self._media_player is not None:
            self._media_player.pause()
        elif self.player is not None:
            self.player.pause()

    def _media_stop(self) -> None:
        if self._using_video_clock and self._media_player is not None:
            # Pausa em 0 ms em vez de stop() para manter o 1º frame visível no miniplayer
            self._media_player.pause()
            self._media_player.setPosition(0)
            self._qt_last_pos_ms = 0
            self._qt_last_pos_time = time.monotonic()
        elif self.player is not None:
            self.player.stop()

    def _media_seek_sample(self, target_sample: int) -> None:
        if self._loaded_audio is None:
            return
        clamped = max(0, min(int(target_sample), max(0, self._loaded_audio.n_frames - 1)))
        if self._using_video_clock and self._media_player is not None:
            target_ms = int(round((clamped / max(1, self._loaded_audio.sample_rate)) * 1000.0))
            self._media_player.setPosition(target_ms)
            self._qt_last_pos_ms = target_ms
            self._qt_last_pos_time = time.monotonic()
        elif self.player is not None:
            self.player.seek_sample(clamped)

    def _resize_video_dock_compact(self, area: Qt.DockWidgetArea) -> None:
        """Mantém o miniplayer compacto para que os gráficos permaneçam predominantes."""
        if self.video_dock.isFloating() or not self.video_dock.isVisible():
            return
        host_w = max(800, self.plots_host.width(), self.width() - 28)
        host_h = max(360, self.plots_host.height(), int(self.height() * 0.62))
        if area in (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea):
            vid_w = max(195, min(260, int(host_w * 0.19)))
            self.plots_host.resizeDocks([self.video_dock], [vid_w], Qt.Orientation.Horizontal)
        else:
            vid_h = max(130, min(185, int(host_h * 0.28)))
            self.plots_host.resizeDocks([self.video_dock], [vid_h], Qt.Orientation.Vertical)

    def _dock_video_to(self, area: Qt.DockWidgetArea) -> None:
        """Acopla o vídeo em Esquerda, Direita, Topo ou Base com proporção compacta."""
        if self._loaded_audio is None or not self._loaded_audio.has_video:
            return
        if self.video_dock.isFloating():
            self.video_dock.set_pip_mode(False)
        self.plots_host.addDockWidget(area, self.video_dock)
        self.video_dock.setVisible(True)
        self.chk_show_video.blockSignals(True)
        self.chk_show_video.setChecked(True)
        self.chk_show_video.blockSignals(False)
        self._resize_video_dock_compact(area)

    def _on_toolbar_pip_clicked(self, checked: bool) -> None:
        if self._loaded_audio is None or not self._loaded_audio.has_video:
            return
        if not self.video_dock.isVisible():
            self.chk_show_video.blockSignals(True)
            self.chk_show_video.setChecked(True)
            self.chk_show_video.blockSignals(False)
            self.video_dock.setVisible(True)
        self.video_dock.set_pip_mode(checked)
        if not checked:
            self._resize_video_dock_compact(self.video_dock.last_dock_area)

    def _on_dock_pip_changed(self, floating: bool) -> None:
        self.btn_pip.blockSignals(True)
        self.btn_pip.setChecked(floating)
        self.btn_pip.blockSignals(False)
        if not floating and self.video_dock.isVisible():
            self._resize_video_dock_compact(self.video_dock.last_dock_area)

    def _on_dock_hide_requested(self) -> None:
        self.video_dock.setVisible(False)
        self.chk_show_video.blockSignals(True)
        self.chk_show_video.setChecked(False)
        self.chk_show_video.blockSignals(False)

    def _on_show_video_toggled(self, checked: bool) -> None:
        has_vid = self._loaded_audio is not None and self._loaded_audio.has_video
        visible = bool(checked and has_vid)
        self.video_dock.setVisible(visible)
        if visible and not self.video_dock.isFloating():
            self._resize_video_dock_compact(self.video_dock.last_dock_area)

    def _on_media_status_changed(self, status) -> None:
        if not self._using_video_clock or self._loaded_audio is None:
            return
        if status == QMediaPlayer.MediaStatus.EndOfMedia and not self.chk_loop.isChecked():
            self._update_player_time_ui(self._loaded_audio.n_frames)
            self._sync_player_buttons()

    def _on_media_error(self, _error, error_string: str) -> None:
        if self._using_video_clock and error_string:
            self.txt_left.setText(f"Erro no player de vídeo:\n{error_string}")
            self._sync_player_buttons()

    def _effective_fps(self) -> int:
        return self._fps_override if self._fps_override is not None else self._profile.fps

    def _update_panel_title(self) -> None:
        self.lbl_panel_title.setText(
            f"Telemetria de Áudio em Tempo Real (fs = {self.sample_rate} Hz | "
            f"Modo: {self._profile.label} · {self._effective_fps()} FPS | A4 = 440 Hz)"
        )

    def _apply_sample_rate(self, sr: int) -> None:
        self.sample_rate = max(8000, int(sr))
        nyq_khz = self.sample_rate / 2000.0
        self.cmb_fft_mode.setItemText(3, f"0 - Nyquist ({nyq_khz:.2f} kHz)")
        self._update_panel_title()
        self._update_zoom_label()

    def _sync_player_buttons(self) -> None:
        if not self._has_media_open():
            return
        playing = self._is_media_playing()
        self.btn_play_pause.setText("⏸ Pausar" if playing else "▶ Tocar")
        self.btn_pause.blockSignals(True)
        self.btn_pause.setChecked(not playing)
        self.btn_pause.setText("PAUSAR / CONTINUAR" if playing else "PAUSADO (CLIQUE P/ CONTINUAR)")
        self.btn_pause.blockSignals(False)

    def _update_player_time_ui(self, sample_idx: int) -> None:
        if self._loaded_audio is None:
            return
        n_frames = max(1, self._loaded_audio.n_frames)
        cur_sec = sample_idx / max(1, self._loaded_audio.sample_rate)
        self.lbl_time.setText(
            f"{format_timestamp(cur_sec)} / {format_timestamp(self._loaded_audio.duration_sec)}"
        )
        if not self._is_scrubbing:
            slider_val = int(round((min(sample_idx, n_frames) / n_frames) * self.sld_seek.maximum()))
            self.sld_seek.blockSignals(True)
            self.sld_seek.setValue(slider_val)
            self.sld_seek.blockSignals(False)

    def _on_open_file_dialog(self) -> None:
        media_exts = " ".join(f"*{ext}" for ext in SUPPORTED_MEDIA_EXTENSIONS)
        audio_exts = " ".join(f"*{ext}" for ext in SUPPORTED_AUDIO_EXTENSIONS)
        video_exts = " ".join(f"*{ext}" for ext in SUPPORTED_VIDEO_EXTENSIONS)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir Arquivo de Áudio ou Vídeo",
            str(BASE_DIR),
            f"Mídia - Áudio e Vídeo ({media_exts});;"
            f"Áudio ({audio_exts});;"
            f"Vídeo ({video_exts});;"
            f"Todos os Arquivos (*)",
        )
        if not file_path:
            return
        try:
            self.open_audio_file(file_path, auto_play=True)
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao Abrir Mídia", str(exc))

    def open_audio_file(
        self,
        file_path: Path | str,
        auto_play: bool = True,
        enable_audio_output: bool = True,
    ) -> None:
        """Carrega um arquivo de áudio ou vídeo e entra no modo Player com FFT instantânea."""
        audio = load_audio_file(file_path, default_sample_rate=self._mic_sample_rate)

        self._stop_stream()
        self._close_player()

        self._loaded_audio = audio
        self._using_video_clock = bool(
            audio.has_video and _HAS_QT_MULTIMEDIA and self._media_player is not None and enable_audio_output
        )

        if self._using_video_clock and self._media_player is not None and self._audio_output is not None:
            self._audio_output.setVolume(self.sld_volume.value() / 100.0)
            self._media_player.setLoops(
                QMediaPlayer.Loops.Infinite if self.chk_loop.isChecked() else 1
            )
            self._media_player.setSource(QUrl.fromLocalFile(str(audio.path)))
        else:
            self.player = AudioFilePlayer(
                audio=audio,
                volume=self.sld_volume.value() / 100.0,
                loop=self.chk_loop.isChecked(),
                chunk_frames=DEFAULT_CHUNK_SIZE,
                enable_audio_output=enable_audio_output,
            )

        self._apply_sample_rate(audio.sample_rate)
        self._peak_hold_dbfs = None
        self._last_player_sample = -1
        self._is_scrubbing = False

        ch_txt = "Mono" if audio.channels == 1 else "Stereo"
        kind_tag = "Vídeo · " if audio.has_video else ""
        name_txt = audio.path.name
        if len(name_txt) > 28:
            name_txt = name_txt[:25] + "..."
        self.lbl_track_name.setText(
            f"{name_txt} ({kind_tag}{audio.sample_rate / 1000.0:.1f} kHz · {ch_txt})"
        )
        self.lbl_track_name.setToolTip(str(audio.path))
        self.player_bar.setVisible(True)

        self.chk_show_video.setVisible(audio.has_video)
        self.btn_pip.setVisible(audio.has_video)
        if audio.has_video:
            self.video_dock.frame_widget.clear("Carregando vídeo...")
            self.video_dock.lbl_title.setText(f"Vídeo · {name_txt}" if len(name_txt) <= 18 else "Vídeo")
            self.chk_show_video.blockSignals(True)
            self.chk_show_video.setChecked(True)
            self.chk_show_video.blockSignals(False)
            self.video_dock.setVisible(True)
            if not self.video_dock.isFloating():
                self._resize_video_dock_compact(self.video_dock.last_dock_area)
            self.btn_pip.blockSignals(True)
            self.btn_pip.setChecked(self.video_dock.isFloating())
            self.btn_pip.blockSignals(False)
        else:
            self.video_dock.frame_widget.clear()
            if self.video_dock.isFloating():
                self.video_dock.set_pip_mode(False)
            self.video_dock.setVisible(False)
            self.btn_pip.blockSignals(True)
            self.btn_pip.setChecked(False)
            self.btn_pip.blockSignals(False)

        mode_title = "Player Vídeo + FFT" if audio.has_video else "Player FFT"
        self.setWindowTitle(f"Sound Analyzer — {mode_title}: {audio.path.name}")

        # Mostra imediatamente o espectro instantâneo do início da faixa
        init_win = audio.get_mono_window(0, self.fft_size)
        self._last_player_sample = 0
        self._update_player_time_ui(0)
        self.process_frame(init_win)

        if auto_play:
            self._media_play()
        elif self._using_video_clock and self._media_player is not None:
            # Força o backend a decodificar e exibir o 1º frame mesmo abrindo pausado
            self._media_player.pause()
        self._sync_player_buttons()

    def _exit_file_mode(self, restart_mic: bool = True) -> None:
        self._close_player()
        self.player_bar.setVisible(False)
        self.chk_show_video.setVisible(False)
        self.btn_pip.setVisible(False)
        self.btn_pip.blockSignals(True)
        self.btn_pip.setChecked(False)
        self.btn_pip.blockSignals(False)
        self.video_dock.frame_widget.clear()
        if self.video_dock.isFloating():
            self.video_dock.set_pip_mode(False)
        self.video_dock.setVisible(False)
        self._apply_sample_rate(self._mic_sample_rate)
        self.setWindowTitle("Sound Analyzer — Osciloscópio Digital & Analisador FFT em Tempo Real")
        self._peak_hold_dbfs = None
        self._last_player_sample = -1
        self._is_scrubbing = False

        if restart_mic:
            self.btn_pause.blockSignals(True)
            self.btn_pause.setChecked(False)
            self.btn_pause.setText("PAUSAR / CONTINUAR")
            self.btn_pause.blockSignals(False)
            self._start_selected_source()
            if not self._timer.isActive():
                self._timer.start()

    def _on_play_pause_clicked(self) -> None:
        if not self._has_media_open():
            return
        if self._is_media_playing():
            self._media_pause()
        else:
            self._media_play()
        self._sync_player_buttons()

    def _on_stop_file_clicked(self) -> None:
        if self._loaded_audio is None:
            return
        self._media_stop()
        self._sync_player_buttons()
        self._update_player_time_ui(0)
        win = self._loaded_audio.get_mono_window(0, self.fft_size)
        self._last_player_sample = 0
        self.process_frame(win)

    def _slider_to_sample(self, slider_val: int) -> int:
        if self._loaded_audio is None or self._loaded_audio.n_frames <= 1:
            return 0
        frac = slider_val / max(1, self.sld_seek.maximum())
        return int(round(frac * (self._loaded_audio.n_frames - 1)))

    def _on_seek_pressed(self) -> None:
        self._is_scrubbing = True

    def _on_seek_moved(self, slider_val: int) -> None:
        if self._loaded_audio is None:
            return
        target = self._slider_to_sample(slider_val)
        cur_sec = target / max(1, self._loaded_audio.sample_rate)
        self.lbl_time.setText(
            f"{format_timestamp(cur_sec)} / {format_timestamp(self._loaded_audio.duration_sec)}"
        )
        # Atualiza o frame do miniplayer de vídeo com leve throttle durante o arraste
        if self._using_video_clock and self._media_player is not None:
            now = time.monotonic()
            if (now - self._last_video_scrub_time) >= 0.06:
                self._last_video_scrub_time = now
                self._media_seek_sample(target)
        win = self._loaded_audio.get_mono_window(target, self.fft_size)
        self._last_player_sample = target
        self.process_frame(win)

    def _on_seek_released(self) -> None:
        self._is_scrubbing = False
        if self._loaded_audio is None:
            return
        target = self._slider_to_sample(self.sld_seek.value())
        self._media_seek_sample(target)
        self._update_player_time_ui(target)
        win = self._loaded_audio.get_mono_window(target, self.fft_size)
        self._last_player_sample = target
        self.process_frame(win)

    def _on_seek_value_changed(self, slider_val: int) -> None:
        # Permite clique direto na trilha do slider ou setas do teclado
        if self._loaded_audio is None or self._is_scrubbing:
            return
        target = self._slider_to_sample(slider_val)
        self._media_seek_sample(target)
        self._update_player_time_ui(target)
        win = self._loaded_audio.get_mono_window(target, self.fft_size)
        self._last_player_sample = target
        self.process_frame(win)

    def _on_volume_changed(self, value: int) -> None:
        self.lbl_vol.setText(f"{value}%")
        vol = value / 100.0
        if self.player is not None:
            self.player.volume = vol
        if self._audio_output is not None:
            self._audio_output.setVolume(vol)

    def _on_loop_toggled(self, checked: bool) -> None:
        if self.player is not None:
            self.player.loop = checked
        if self._media_player is not None and _HAS_QT_MULTIMEDIA:
            self._media_player.setLoops(QMediaPlayer.Loops.Infinite if checked else 1)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS:
                    try:
                        self.open_audio_file(p, auto_play=True)
                    except Exception as exc:
                        QMessageBox.critical(self, "Erro ao Abrir Mídia", str(exc))
                    return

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
        if not self._has_media_open() and not was_paused:
            self._start_selected_source()

    def _on_source_changed(self, _index: int) -> None:
        if self._has_media_open():
            self._exit_file_mode(restart_mic=True)
            return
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

        if self._loaded_audio is not None:
            pos = self._current_media_sample()
            samples = self._loaded_audio.get_mono_window(pos, self.fft_size)
            self._last_player_sample = pos
            self.process_frame(samples)
            return

        if not self.btn_pause.isChecked() and self.stream is not None:
            self._start_selected_source()

    def _on_profile_changed(self, _index: int) -> None:
        key = str(self.cmb_profile.currentData() or "full")
        self.apply_profile(key, keep_fft_size=False, reprocess=True)

    def apply_profile(
        self,
        profile_key: str,
        *,
        keep_fft_size: bool = False,
        reprocess: bool = True,
    ) -> None:
        """Aplica um perfil modular de desempenho (Completo, Leve ou Só FFT)."""
        prof = PERFORMANCE_PROFILES.get(profile_key, PERFORMANCE_PROFILES["full"])
        self._profile = prof
        self._frame_seq = 0

        idx_prof = self.cmb_profile.findData(prof.key)
        if idx_prof >= 0:
            self.cmb_profile.blockSignals(True)
            self.cmb_profile.setCurrentIndex(idx_prof)
            self.cmb_profile.blockSignals(False)

        eff_fps = self._effective_fps()
        self._timer.setInterval(max(16, int(round(1000.0 / max(1, eff_fps)))))

        self.wave_plot.set_antialiasing(prof.antialiasing)
        self.fft_plot.set_antialiasing(prof.antialiasing)
        self.wave_plot.setVisible(prof.show_waveform)
        self.sld_win.setEnabled(prof.show_waveform)
        self.sld_pan.setEnabled(prof.show_waveform)

        self.chk_show_peak.blockSignals(True)
        self.chk_show_peak.setChecked(prof.show_peak_by_default)
        self.chk_show_peak.blockSignals(False)

        self.chk_detect_chords.blockSignals(True)
        self.chk_detect_chords.setChecked(prof.enable_chords_by_default)
        self.chk_detect_chords.blockSignals(False)

        self.chk_show_note.blockSignals(True)
        self.chk_show_note.setChecked(prof.show_note_by_default)
        self.chk_show_note.setEnabled(not prof.enable_chords_by_default)
        self.chk_show_note.setToolTip(
            "Exibe a linha da fundamental, harmônicos e nota musical monofônica no gráfico FFT"
        )
        self.chk_show_note.blockSignals(False)

        if not prof.enable_chords_by_default:
            self._chord = None
        if not prof.always_compute_pitch and not prof.show_note_by_default:
            self._pitch = None

        target_fft = self.fft_size if keep_fft_size else prof.fft_size
        fft_changed = target_fft != self.fft_size
        if fft_changed:
            idx_sz = self.cmb_fft_size.findData(target_fft)
            if idx_sz >= 0:
                self.cmb_fft_size.blockSignals(True)
                self.cmb_fft_size.setCurrentIndex(idx_sz)
                self.cmb_fft_size.blockSignals(False)
            self.fft_size = target_fft
            self._peak_hold_dbfs = None
            cur_win = min(self.sld_win.value(), self.fft_size)
            self.sld_win.blockSignals(True)
            self.sld_win.setRange(64, self.fft_size)
            self.sld_win.setValue(max(64, cur_win))
            self.sld_win.blockSignals(False)
            self._update_zoom_label()
            if not self._has_media_open() and not self.btn_pause.isChecked() and self.stream is not None:
                self._start_selected_source()

        self._update_panel_title()

        if reprocess:
            if self._loaded_audio is not None and fft_changed:
                pos = self._current_media_sample()
                samples = self._loaded_audio.get_mono_window(pos, self.fft_size)
                self._last_player_sample = pos
                self.process_frame(samples, force_full=True)
            elif self._samples is not None and self._samples.size > 0:
                self.process_frame(self._samples, force_full=True)

    def _current_analysis_config(self, *, run_slow: bool = True) -> AnalysisConfig:
        chord_active = self.chk_detect_chords.isChecked()
        pitch_needed = self._profile.always_compute_pitch or (
            (not chord_active) and self.chk_show_note.isChecked()
        )
        return AnalysisConfig(
            enable_waveform=self._profile.show_waveform,
            enable_acf=self._profile.show_waveform and self._profile.enable_acf,
            enable_pitch=run_slow and pitch_needed,
            enable_chords=run_slow and chord_active,
            enable_metrics=True,
        )

    def _on_show_peak_toggled(self, _checked: bool) -> None:
        self._redraw_current_frame()

    def _on_show_note_toggled(self, checked: bool) -> None:
        if checked and self._pitch is None and not self.chk_detect_chords.isChecked():
            if self._samples is not None and self._samples.size > 0:
                self._pitch = estimate_harmonic_pitch(self._samples, self.sample_rate)
            self._update_telemetry()
        elif not checked and not self._profile.always_compute_pitch:
            self._pitch = None
            self._update_telemetry()
        self._redraw_current_frame()

    def _on_detect_chords_toggled(self, checked: bool) -> None:
        self.chk_show_note.setEnabled(not checked)
        if checked:
            self.chk_show_note.setToolTip(
                "Indisponível enquanto 'Detectar Acordes' estiver ativo "
                "(a marcação monofônica é ocultada automaticamente)"
            )
            if not self._profile.always_compute_pitch:
                self._pitch = None
            if self._samples is not None and self._samples.size > 0:
                self._chord = estimate_chord_notes(self._samples, self.sample_rate)
        else:
            self.chk_show_note.setToolTip(
                "Exibe a linha da fundamental, harmônicos e nota musical monofônica no gráfico FFT"
            )
            self._chord = None
            if (
                self.chk_show_note.isChecked()
                and self._pitch is None
                and self._samples is not None
                and self._samples.size > 0
            ):
                self._pitch = estimate_harmonic_pitch(self._samples, self.sample_rate)
        self._redraw_current_frame()
        self._update_telemetry()

    def _on_peak_hold_toggled(self, checked: bool) -> None:
        if not checked:
            self._peak_hold_dbfs = None
        self._redraw_current_frame()

    def _reset_peak_hold(self) -> None:
        self._peak_hold_dbfs = None
        self._redraw_current_frame()

    def _on_pause_toggled(self, paused: bool) -> None:
        if self._has_media_open():
            if paused:
                self._media_pause()
            else:
                self._media_play()
            self._sync_player_buttons()
            return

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
        if self._loaded_audio is not None:
            if self.player is not None and self.player.last_error:
                self.txt_left.setText(f"Erro na reprodução do arquivo:\n{self.player.last_error}")
                self._sync_player_buttons()
                return

            if not self._is_media_playing():
                if self.player is not None and self.player.finished:
                    self._update_player_time_ui(self._loaded_audio.n_frames)
                    self._sync_player_buttons()
                return

            if not self._is_scrubbing:
                pos = self._current_media_sample()
                self._update_player_time_ui(pos)
                if pos != self._last_player_sample:
                    self._last_player_sample = pos
                    samples = self._loaded_audio.get_mono_window(pos, self.fft_size)
                    self.process_frame(samples, force_full=False)
            return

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
        self.process_frame(samples, force_full=False)

    def process_frame(self, samples: np.ndarray, *, force_full: bool = True) -> None:
        """Executa o pipeline DSP modular conforme o perfil ativo e atualiza a UI."""
        run_slow = force_full or (self._frame_seq % max(1, self._profile.slow_divider) == 0)
        self._frame_seq += 1

        cfg = self._current_analysis_config(run_slow=run_slow)
        res = analyze_audio_frame(samples, self.sample_rate, config=cfg)

        self._samples = res.samples
        self._trig = res.trigger
        self._per = res.period
        self._spec = res.spectrum
        self._metrics = res.metrics

        if run_slow:
            self._pitch = res.pitch
            self._chord = res.chord
        else:
            if not self.chk_detect_chords.isChecked():
                self._chord = None
            if not self._profile.always_compute_pitch and not self.chk_show_note.isChecked():
                self._pitch = None

        if self.chk_peak_hold.isChecked():
            if self._peak_hold_dbfs is None or self._peak_hold_dbfs.size != self._spec.mag_dbfs.size:
                self._peak_hold_dbfs = self._spec.mag_dbfs.copy()
            else:
                self._peak_hold_dbfs = np.maximum(self._peak_hold_dbfs, self._spec.mag_dbfs)

        self._redraw_current_frame()
        if run_slow:
            self._update_telemetry()

    def _redraw_current_frame(self) -> None:
        if self._samples is None or self._spec is None:
            return

        if self._profile.show_waveform and self._trig is not None and self._per is not None:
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
            metrics = self._metrics or compute_audio_metrics(self._samples, self.sample_rate)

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
        f_max = (self.sample_rate / 2.0) if mode_idx == 3 else min(f_max_mode, self.sample_rate / 2.0)

        chord_mode = self.chk_detect_chords.isChecked()
        show_peak = self.chk_show_peak.isChecked()
        show_note = (not chord_mode) and self.chk_show_note.isChecked()

        peak_label = ""
        if math.isfinite(self._spec.peak_frequency) and self._spec.peak_dbfs > -95.0:
            peak_label = f"Pico: {self._spec.peak_frequency:.1f} Hz"

        fundamental_freq = float("nan")
        note_label = ""
        harmonic_freqs = None
        harmonic_dbfs = None
        if show_note and self._pitch is not None and self._pitch.valid:
            fundamental_freq = self._pitch.fundamental_hz
            note = frequency_to_musical_note(fundamental_freq)
            harmonic_freqs = self._pitch.harmonic_freqs
            harmonic_dbfs = self._pitch.harmonic_dbfs
            if note.valid:
                note_label = f"{note.note_name} ({note.cents:+d}c) · {fundamental_freq:.1f} Hz"
            else:
                note_label = f"f0: {fundamental_freq:.1f} Hz"

        chord_notes: list[tuple[float, float, str]] = []
        chord_summary = ""
        if chord_mode and self._chord is not None and self._chord.valid:
            chord_notes = [
                (dn.freq_hz, dn.peak_dbfs, dn.note_name)
                for dn in self._chord.notes
            ]
            chord_summary = self._chord.formatted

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
            show_peak=show_peak,
            show_note=show_note,
            chord_notes=chord_notes,
            chord_summary=chord_summary,
        )

    def _update_telemetry(self) -> None:
        if self._samples is None or self._spec is None:
            return

        metrics = self._metrics or compute_audio_metrics(self._samples, self.sample_rate)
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
        elif self._pitch is None and not self._profile.always_compute_pitch:
            note_line = "desativado (modo leve)"
        else:
            note_line = "sem nota tonal / silêncio"

        if math.isfinite(self._spec.peak_frequency) and self._spec.peak_dbfs > -95.0:
            peak_txt = f"{self._spec.peak_frequency:7.2f} Hz ({self._spec.peak_dbfs:+.1f} dBFS)"
        else:
            peak_txt = "silêncio"

        if self._per is None or self._per.method == "skipped":
            acf_txt = "desativado (modo leve)"
        elif self._per.is_periodic:
            acf_txt = f"{self._per.freq_hz:6.1f} Hz (T={self._per.period_sec * 1e3:.2f} ms)"
        else:
            acf_txt = "aperiódico"

        centroid_txt = (
            f"{self._spec.spectral_centroid_hz:.1f} Hz"
            if math.isfinite(self._spec.spectral_centroid_hz)
            else "---"
        )
        trig_txt = self._trig.trig_str if self._trig is not None else "Só FFT (onda oculta)"

        left_lines = [
            f"NOTA (HARMÔNICOS): {note_line}",
            f"PICO FFT / ACF   : {peak_txt} | ACF: {acf_txt}",
            f"TAXA / RESOLUÇÃO : fs = {self.sample_rate} Hz | N = {self._samples.size} (df = {df_hz:.2f} Hz)",
            f"TRIGGER / TIMBRE : {trig_txt} | Centróide: {centroid_txt}",
        ]
        if self.chk_detect_chords.isChecked():
            if self._chord is not None and self._chord.valid:
                n_notes = len(self._chord.notes)
                unit = "nota" if n_notes == 1 else "notas"
                chord_txt = f"{self._chord.formatted} ({n_notes} {unit})"
            else:
                chord_txt = "sem notas / silêncio"
            left_lines.insert(1, f"ACORDE (NOTAS)   : {chord_txt}")

        self.txt_left.setText("\n".join(left_lines))

        clip_txt = "ALERTA: CLIPPING!" if metrics.is_clipping else "OK (sem clipping)"
        if self._loaded_audio is not None:
            if self._is_scrubbing and self._last_player_sample >= 0:
                display_sec = self._last_player_sample / max(1, self._loaded_audio.sample_rate)
            else:
                display_sec = self._current_media_sec()
            pos_str = format_timestamp(display_sec)
            dur_str = format_timestamp(self._loaded_audio.duration_sec)
            src_label = f"{self._loaded_audio.path.name} ({pos_str}/{dur_str})"
            active_prefix = "VÍDEO ATIVO      " if self._loaded_audio.has_video else "ARQUIVO ATIVO    "
        else:
            src_label = self.stream.source.label if self.stream is not None else self.cmb_source.currentText()
            active_prefix = "ENTRADA ATIVA    "
        if len(src_label) > 46:
            src_label = src_label[:43] + "..."

        status_line = (
            f"SALVO EM         : {self._status_flash_text}"
            if self._status_flash_text
            else f"{active_prefix}: {src_label}"
        )

        self.txt_right.setText(
            f"NÍVEL RMS / PICO : RMS = {metrics.rms_dbfs:6.1f} dBFS | Pico = {metrics.peak_dbfs:6.1f} dBFS\n"
            f"CREST / EXCURSÃO : Crest = {metrics.crest_factor_db:4.1f} dB | Vpp = {metrics.vpp:.3f} | DC = {metrics.dc_offset:+.4f}\n"
            f"ZCR / CLIPPING   : ZCR = {metrics.zcr_hz:6.1f} Hz | {clip_txt}\n"
            f"{status_line}"
        )

    def _on_save_clicked(self) -> None:
        if self._samples is None or self._samples.size == 0:
            return

        if self._loaded_audio is not None:
            kind = "Vídeo" if self._loaded_audio.has_video else "Arquivo"
            src_label = f"{kind}: {self._loaded_audio.path.name} @ {format_timestamp(self._current_media_sec())}"
        else:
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
        self._close_player()
        if self.video_dock.isFloating():
            self.video_dock.setVisible(False)
        super().closeEvent(event)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sound Analyzer — Osciloscópio Digital & Analisador FFT em Tempo Real."
    )
    parser.add_argument(
        "media_file",
        nargs="?",
        default=None,
        help="Opcional: caminho para um arquivo de áudio (.wav/.mp3/.flac/...) ou vídeo (.mp4/.mkv/.webm/...).",
    )
    parser.add_argument(
        "--profile",
        choices=("full", "lite", "fft-only"),
        default="full",
        help="Perfil de desempenho: 'full' (Completo), 'lite' (Leve p/ laptop) ou 'fft-only' (Só FFT).",
    )
    parser.add_argument(
        "--lite",
        action="store_true",
        help="Atalho para --profile lite (2048 amostras, 20 FPS, nota/acordes/ACF desativados).",
    )
    parser.add_argument(
        "--fft-only",
        action="store_true",
        help="Atalho para --profile fft-only (modo leve + oculta forma de onda).",
    )
    parser.add_argument(
        "--fft-size",
        type=int,
        choices=(2048, 4096, 8192),
        default=None,
        help="Sobrepõe o tamanho do bloco FFT inicial (2048, 4096 ou 8192 amostras).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Sobrepõe a taxa alvo de atualização da interface em FPS (ex.: 15, 20, 30).",
    )
    args, qt_args = parser.parse_known_args()

    profile_key = "fft_only" if args.fft_only else ("lite" if args.lite else args.profile.replace("-", "_"))

    app = QApplication([sys.argv[0], *qt_args])
    # Permite encerrar limpo com Ctrl+C no terminal
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    sig_timer = QTimer()
    sig_timer.start(200)
    sig_timer.timeout.connect(lambda: None)

    window = SoundOscilloscopeWindow(
        fft_size=args.fft_size,
        auto_start_audio=(args.media_file is None),
        profile=profile_key,
        fps=args.fps,
    )
    if args.media_file:
        try:
            window.open_audio_file(args.media_file, auto_play=True)
        except Exception as exc:
            QMessageBox.critical(window, "Erro ao Abrir Mídia", str(exc))
            window._start_selected_source()
            window._timer.start()

    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
