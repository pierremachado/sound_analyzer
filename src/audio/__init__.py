"""Captura de áudio em tempo real e player de arquivos (.wav, .mp3) sincronizado."""

from .file_player import (
    SUPPORTED_AUDIO_EXTENSIONS,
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
    "format_timestamp",
    "list_audio_inputs",
    "load_audio_file",
]
