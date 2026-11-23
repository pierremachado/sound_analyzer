"""Widgets gráficos de alta taxa de quadros (Qt6 QPainter) para onda, FFT e vídeo."""

from .plots import SpectrumPlotWidget, WaveformPlotWidget
from .video_dock import VideoDockWidget, VideoFrameWidget

__all__ = [
    "WaveformPlotWidget",
    "SpectrumPlotWidget",
    "VideoDockWidget",
    "VideoFrameWidget",
]
