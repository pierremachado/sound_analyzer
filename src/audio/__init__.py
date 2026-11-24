"""Captura de áudio em tempo real (microfone, monitor do sistema e dispositivos)."""

from .stream import AudioInputStream, AudioSource, list_audio_inputs

__all__ = [
    "AudioInputStream",
    "AudioSource",
    "list_audio_inputs",
]
