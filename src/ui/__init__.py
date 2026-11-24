"""Widgets gráficos de alta taxa de quadros (Qt6 QPainter) para onda, FFT e vídeo."""

from .plot_dock import PlotDockWidget
from .plots import SpectrumPlotWidget, WaveformPlotWidget
from .responsive import ElidedLabel, FlowLayout, LayoutTier, classify_layout_tier, make_control_group
from .video_dock import VideoDockWidget, VideoFrameWidget

__all__ = [
    "PlotDockWidget",
    "WaveformPlotWidget",
    "SpectrumPlotWidget",
    "VideoDockWidget",
    "VideoFrameWidget",
    "ElidedLabel",
    "FlowLayout",
    "LayoutTier",
    "classify_layout_tier",
    "make_control_group",
]
