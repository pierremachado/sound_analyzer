"""Widgets gráficos de alta taxa de quadros (Qt6 QPainter) para onda, FFT, STFT e vídeo."""

from .plot_dock import PlotDockWidget
from .plots import SpectrumPlotWidget, WaveformPlotWidget
from .responsive import ElidedLabel, FlowLayout, LayoutTier, classify_layout_tier, make_control_group
from .spectrogram_window import COLORMAP_NAMES, SpectrogramPlotWidget, SpectrogramWindow
from .video_dock import VideoDockWidget, VideoFrameWidget

__all__ = [
    "COLORMAP_NAMES",
    "PlotDockWidget",
    "WaveformPlotWidget",
    "SpectrumPlotWidget",
    "SpectrogramPlotWidget",
    "SpectrogramWindow",
    "VideoDockWidget",
    "VideoFrameWidget",
    "ElidedLabel",
    "FlowLayout",
    "LayoutTier",
    "classify_layout_tier",
    "make_control_group",
]
