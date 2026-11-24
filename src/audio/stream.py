"""Stream de entrada de áudio em tempo real com ring buffer em thread dedicada.

Suporta nativamente:
  - PipeWire / PulseAudio via `parec` (streaming contínuo float32le de baixa latência)
  - PortAudio via `pyaudio` (callback assíncrono nativo)
  - PortAudio via `sounddevice` (fallback opcional caso instalado)
"""

from __future__ import annotations

from dataclasses import dataclass
import shutil
import subprocess
import threading
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class AudioSource:
    label: str
    backend: str  # "parec" | "pyaudio" | "sounddevice"
    device: str | int


def _has_pulse_daemon() -> bool:
    """Verifica se parec e pactl estão disponíveis e o servidor PipeWire/Pulse responde."""
    if shutil.which("parec") is None or shutil.which("pactl") is None:
        return False
    try:
        res = subprocess.run(
            ["pactl", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def list_audio_inputs() -> list[AudioSource]:
    """Enumera fontes de entrada de áudio disponíveis no sistema."""
    sources: list[AudioSource] = []

    if _has_pulse_daemon():
        sources.append(
            AudioSource(
                label="Microfone Padrão (PipeWire/Pulse)",
                backend="parec",
                device="@DEFAULT_SOURCE@",
            )
        )
        sources.append(
            AudioSource(
                label="Monitor do Sistema / Áudio do PC (PipeWire/Pulse)",
                backend="parec",
                device="@DEFAULT_MONITOR@",
            )
        )

        try:
            res = subprocess.run(
                ["pactl", "list", "short", "sources"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0 and res.stdout:
                for raw_line in res.stdout.splitlines():
                    parts = raw_line.strip().split("\t")
                    if len(parts) >= 2:
                        dev_name = parts[1].strip()
                        if not dev_name:
                            continue
                        short = dev_name if len(dev_name) <= 48 else f"{dev_name[:45]}..."
                        tag = "Monitor" if ".monitor" in dev_name else "Mic/Linha"
                        sources.append(
                            AudioSource(
                                label=f"{tag}: {short}",
                                backend="parec",
                                device=dev_name,
                            )
                        )
        except Exception:
            pass

    # Fallback via PyAudio (PortAudio)
    try:
        import pyaudio  # type: ignore

        if not sources:
            pa = pyaudio.PyAudio()
            try:
                for idx in range(pa.get_device_count()):
                    dev = pa.get_device_info_by_index(idx)
                    if int(dev.get("maxInputChannels", 0)) > 0:
                        name = str(dev.get("name", f"Device {idx}"))
                        sources.append(
                            AudioSource(
                                label=f"PyAudio [{idx}]: {name}",
                                backend="pyaudio",
                                device=idx,
                            )
                        )
            finally:
                pa.terminate()
        else:
            # Oferece entrada padrão PyAudio sem disparar enumeração ALSA ruidosa no startup
            sources.append(
                AudioSource(
                    label="PyAudio (Dispositivo Padrão)",
                    backend="pyaudio",
                    device=-1,
                )
            )
    except Exception:
        pass

    # Fallback opcional via sounddevice (PortAudio)
    try:
        import sounddevice as sd  # type: ignore

        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0:
                name = str(dev.get("name", f"Device {idx}"))
                sources.append(
                    AudioSource(
                        label=f"PortAudio [{idx}]: {name}",
                        backend="sounddevice",
                        device=idx,
                    )
                )
    except Exception:
        pass

    return sources


def _read_exact(stream, n_bytes: int) -> bytes:
    """Lê exatamente `n_bytes` de um pipe binário (ou retorna menos em EOF)."""
    chunks = bytearray()
    remaining = n_bytes
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            break
        chunks.extend(data)
        remaining -= len(data)
    return bytes(chunks)


class AudioInputStream:
    """Captura contínua de áudio em background com buffer circular thread-safe."""

    def __init__(
        self,
        source: Optional[AudioSource] = None,
        sample_rate: int = 44100,
        buffer_size: int = 8192,
        chunk_size: int = 1024,
    ) -> None:
        if source is None:
            available = list_audio_inputs()
            if not available:
                raise RuntimeError(
                    "Nenhuma fonte de áudio encontrada. Verifique se PipeWire/PulseAudio "
                    "está ativo (`parec`/`pactl`) ou instale `sounddevice`."
                )
            source = available[0]

        self.source = source
        self.sample_rate = int(sample_rate)
        self.buffer_size = int(buffer_size)
        self.chunk_size = int(chunk_size)

        self._lock = threading.Lock()
        self._ring = np.zeros(self.buffer_size, dtype=np.float64)
        self._write_pos = 0
        self._total_samples = 0
        self._frame_counter = 0

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._pa = None
        self._pa_stream = None
        self._sd_stream = None
        self._running = False
        self.last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def frame_counter(self) -> int:
        with self._lock:
            return self._frame_counter

    @property
    def total_samples(self) -> int:
        with self._lock:
            return self._total_samples

    def _push_samples(self, block: np.ndarray) -> None:
        n = block.size
        if n == 0:
            return
        with self._lock:
            if n >= self.buffer_size:
                self._ring[:] = block[-self.buffer_size :]
                self._write_pos = 0
            else:
                end = self._write_pos + n
                if end <= self.buffer_size:
                    self._ring[self._write_pos : end] = block
                else:
                    first = self.buffer_size - self._write_pos
                    self._ring[self._write_pos :] = block[:first]
                    self._ring[: n - first] = block[first:]
                self._write_pos = end % self.buffer_size
            self._total_samples += n
            self._frame_counter += 1

    def get_latest(self, n_samples: Optional[int] = None) -> tuple[np.ndarray, int]:
        """Retorna cópia cronológica das últimas `n_samples` amostras e o contador de frames."""
        with self._lock:
            count = self.buffer_size if n_samples is None else min(int(n_samples), self.buffer_size)
            if count <= 0:
                return np.empty(0, dtype=np.float64), self._frame_counter

            start = (self._write_pos - count) % self.buffer_size
            if start < self._write_pos:
                out = self._ring[start : self._write_pos].copy()
            elif count == self.buffer_size and self._write_pos == 0:
                out = self._ring.copy()
            else:
                out = np.concatenate((self._ring[start:], self._ring[: self._write_pos]))
            return out, self._frame_counter

    def start(self) -> None:
        """Inicia captura contínua em background."""
        if self._running:
            return

        self._stop_event.clear()
        self.last_error = None

        if self.source.backend == "parec":
            self._start_parec()
        elif self.source.backend == "pyaudio":
            self._start_pyaudio()
        elif self.source.backend == "sounddevice":
            self._start_sounddevice()
        else:
            raise ValueError(f"Backend de áudio desconhecido: {self.source.backend}")

        self._running = True

    def _start_parec(self) -> None:
        latency_ms = max(15, min(60, round((self.chunk_size / self.sample_rate) * 1000)))
        cmd = [
            "parec",
            "--raw",
            "--format=float32le",
            f"--rate={self.sample_rate}",
            "--channels=1",
            f"--latency-msec={latency_ms}",
            "-d",
            str(self.source.device),
            "--client-name=SoundAnalyzer",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self._thread = threading.Thread(
            target=self._parec_reader_loop,
            name="ParecAudioReader",
            daemon=True,
        )
        self._thread.start()

    def _parec_reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            self._running = False
            return

        chunk_bytes = self.chunk_size * 4  # float32 = 4 bytes
        try:
            while not self._stop_event.is_set():
                raw = _read_exact(proc.stdout, chunk_bytes)
                if len(raw) < 4:
                    if not self._stop_event.is_set():
                        self.last_error = (
                            f"Stream de áudio encerrado inesperadamente ({self.source.device})."
                        )
                    break
                usable = (len(raw) // 4) * 4
                samples = np.frombuffer(raw[:usable], dtype="<f4").astype(np.float64)
                np.nan_to_num(samples, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
                self._push_samples(samples)
        except Exception as exc:
            if not self._stop_event.is_set():
                self.last_error = f"Erro na leitura do microfone: {exc}"
        finally:
            self._running = False

    def _start_pyaudio(self) -> None:
        import pyaudio  # type: ignore

        pa = pyaudio.PyAudio()
        dev_idx = self.source.device if isinstance(self.source.device, int) and self.source.device >= 0 else None

        def callback(in_data, _frame_count, _time_info, _status_flags):
            if not self._stop_event.is_set() and in_data:
                samples = np.frombuffer(in_data, dtype=np.float32).astype(np.float64)
                np.nan_to_num(samples, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
                self._push_samples(samples)
            return (None, pyaudio.paContinue)

        try:
            stream = pa.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.sample_rate,
                input=True,
                input_device_index=dev_idx,
                frames_per_buffer=self.chunk_size,
                stream_callback=callback,
            )
            stream.start_stream()
        except Exception:
            pa.terminate()
            raise

        self._pa = pa
        self._pa_stream = stream

    def _start_sounddevice(self) -> None:
        import sounddevice as sd  # type: ignore

        def callback(indata, _frames, _time_info, status) -> None:
            if status:
                self.last_error = str(status)
            if not self._stop_event.is_set():
                samples = np.asarray(indata[:, 0], dtype=np.float64)
                np.nan_to_num(samples, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
                self._push_samples(samples)

        self._sd_stream = sd.InputStream(
            device=self.source.device,
            samplerate=self.sample_rate,
            channels=1,
            blocksize=self.chunk_size,
            dtype="float32",
            callback=callback,
        )
        self._sd_stream.start()

    def stop(self) -> None:
        """Interrompe a captura e libera todos os recursos de áudio."""
        self._stop_event.set()
        self._running = False

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        if self._thread is not None:
            self._thread.join(timeout=0.6)
            self._thread = None

        if self._pa_stream is not None:
            try:
                self._pa_stream.stop_stream()
                self._pa_stream.close()
            except Exception:
                pass
            self._pa_stream = None

        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None

    def __enter__(self) -> "AudioInputStream":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
