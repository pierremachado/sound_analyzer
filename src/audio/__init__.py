"""Captura de áudio em tempo real (PipeWire/PulseAudio via parec + fallback sounddevice)."""

from .stream import AudioInputStream, AudioSource, list_audio_inputs

__all__ = ["AudioInputStream", "AudioSource", "list_audio_inputs"]
