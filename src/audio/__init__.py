"""Captura de áudio em tempo real e player de arquivos de áudio/vídeo sincronizado."""

from .file_player import (
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_MEDIA_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    AudioFilePlayer,
    LoadedAudio,
    format_timestamp,
    load_audio_file,
)
from .stream import AudioInputStream, AudioSource, list_audio_inputs

__all__ = [
    "AudioFilePlayer",
    "AudioInputStream",
    "AudioSource",
    "LoadedAudio",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "SUPPORTED_MEDIA_EXTENSIONS",
    "SUPPORTED_VIDEO_EXTENSIONS",
    "format_timestamp",
    "list_audio_inputs",
    "load_audio_file",
]
