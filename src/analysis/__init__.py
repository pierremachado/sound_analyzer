"""Pipeline modular de análise de áudio e perfis de desempenho."""

from .pipeline import (
    PERFORMANCE_PROFILES,
    PROFILE_ORDER,
    AnalysisConfig,
    FrameAnalysis,
    PerformanceProfile,
    analyze_audio_frame,
)

__all__ = [
    "AnalysisConfig",
    "FrameAnalysis",
    "PERFORMANCE_PROFILES",
    "PROFILE_ORDER",
    "PerformanceProfile",
    "analyze_audio_frame",
]
