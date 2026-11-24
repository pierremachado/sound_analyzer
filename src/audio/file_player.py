"""Carregamento e reprodução em tempo real de arquivos de áudio (.wav, .mp3, etc.).

Fornece um player sincronizado para análise espectral instantânea (FFT no instante
atual da reprodução):
  - Decodifica `.wav` nativamente (via `scipy.io.wavfile` / `wave`) e `.mp3`
    (além de `.flac`, `.ogg`, `.m4a`, `.opus`) via `ffmpeg`.
  - Reproduz em tempo real pelo PipeWire/PulseAudio (`pacat`) com fallback para
    `pyaudio` e relógio silencioso (para testes offscreen ou ambientes sem saída).
  - Expõe janela instantânea mono de `N` amostras sincronizada com o instante atual
    da música, independente do volume de escuta.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Optional
import numpy as np

from .stream import _has_pulse_daemon


SUPPORTED_AUDIO_EXTENSIONS = (
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".oga",
    ".opus",
    ".m4a",
    ".aac",
    ".wma",
    ".aiff",
    ".aif",
    ".aifc",
    ".alac",
    ".caf",
    ".amr",
    ".wv",
    ".ape",
    ".ac3",
    ".mka",
    ".weba",
)

SUPPORTED_VIDEO_EXTENSIONS = (
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
    ".avi",
    ".m4v",
    ".wmv",
    ".flv",
    ".mpg",
    ".mpeg",
    ".ts",
    ".m2ts",
    ".3gp",
    ".ogv",
)

SUPPORTED_MEDIA_EXTENSIONS = SUPPORTED_AUDIO_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS


@dataclass
class LoadedAudio:
    path: Path
    sample_rate: int
    channels: int
    pcm: np.ndarray  # float32 com shape (n_frames, channels) em [-1.0, 1.0]
    has_video: bool = False

    @property
    def n_frames(self) -> int:
        return int(self.pcm.shape[0])

    @property
    def duration_sec(self) -> float:
        return (self.n_frames / self.sample_rate) if self.sample_rate > 0 else 0.0

    def get_mono_window(self, center_sample: int, n_samples: int) -> np.ndarray:
        """Retorna janela instantânea mono (float64) centrada em `center_sample`."""
        n = max(1, int(n_samples))
        if self.n_frames <= 0:
            return np.zeros(n, dtype=np.float64)

        start = int(center_sample) - (n // 2)
        end = start + n

        src_start = max(0, start)
        src_end = min(self.n_frames, end)
        out = np.zeros(n, dtype=np.float64)
        if src_end > src_start:
            dst_start = src_start - start
            dst_end = dst_start + (src_end - src_start)
            seg = self.pcm[src_start:src_end]
            if seg.shape[1] == 1:
                out[dst_start:dst_end] = seg[:, 0].astype(np.float64)
            else:
                out[dst_start:dst_end] = np.mean(seg, axis=1, dtype=np.float64)
        return out


def _probe_has_video(path: Path) -> bool:
    """Detecta se o arquivo possui trilha de vídeo real (ignora capas attached_pic)."""
    if shutil.which("ffprobe") is None:
        return path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v",
                "-show_entries",
                "stream=codec_type:stream_disposition=attached_pic",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            for raw_line in res.stdout.splitlines():
                parts = [p.strip().lower() for p in raw_line.split(",") if p.strip()]
                if parts and parts[0] == "video":
                    is_attached_pic = len(parts) >= 2 and parts[1] == "1"
                    if not is_attached_pic:
                        return True
            return False
    except Exception:
        pass
    return path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def _probe_audio_info(path: Path, default_sr: int = 44100) -> tuple[int, int]:
    """Consulta sample_rate e canais nativos via ffprobe (parsing por chave=valor)."""
    if shutil.which("ffprobe") is None:
        return default_sr, 2
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate,channels",
                "-of",
                "default=noprint_wrappers=1:nokey=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            sr = default_sr
            ch = 2
            for raw_line in res.stdout.splitlines():
                if "=" not in raw_line:
                    continue
                key, val = raw_line.split("=", 1)
                key = key.strip().lower()
                val = val.strip()
                if key == "sample_rate" and val.isdigit():
                    parsed_sr = int(val)
                    if 8000 <= parsed_sr <= 192000:
                        sr = parsed_sr
                elif key == "channels" and val.isdigit():
                    parsed_ch = int(val)
                    ch = 1 if parsed_ch <= 1 else 2
            return sr, ch
    except Exception:
        pass
    return default_sr, 2


def _load_wav_native(path: Path) -> LoadedAudio:
    """Carrega arquivos WAV PCM/float nativamente via scipy.io.wavfile."""
    from scipy.io import wavfile  # type: ignore

    sr, data = wavfile.read(str(path))
    if int(sr) <= 0:
        raise ValueError(f"Taxa de amostragem inválida no WAV: {sr}")
    arr = np.asarray(data)
    if arr.size == 0:
        raise ValueError(f"O arquivo '{path.name}' não contém amostras de áudio válidas.")

    if arr.dtype == np.uint8:
        pcm = (arr.astype(np.float32) - 128.0) / 128.0
    elif arr.dtype == np.int16:
        pcm = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        pcm = arr.astype(np.float32) / 2147483648.0
    elif np.issubdtype(arr.dtype, np.floating):
        pcm = arr.astype(np.float32)
    else:
        raise ValueError(f"Formato WAV não suportado nativamente: {arr.dtype}")

    np.nan_to_num(pcm, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)

    if pcm.ndim == 1:
        pcm = pcm.reshape(-1, 1)
    elif pcm.shape[1] > 2:
        # Delega arquivos multicanal (>2 ch, ex. 5.1) ao ffmpeg para downmix adequado
        raise ValueError(f"WAV multicanal ({pcm.shape[1]} canais): usar downmix via ffmpeg.")

    return LoadedAudio(
        path=path,
        sample_rate=int(sr),
        channels=int(pcm.shape[1]),
        pcm=np.ascontiguousarray(pcm, dtype=np.float32),
    )


def _load_via_ffmpeg(path: Path, default_sample_rate: int = 44100) -> LoadedAudio:
    """Decodifica qualquer arquivo de áudio (.mp3, .wav, .flac, .ogg...) via ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"Não foi possível decodificar '{path.name}': `ffmpeg` não encontrado no PATH."
        )

    sr, channels = _probe_audio_info(path, default_sr=default_sample_rate)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-f",
        "f32le",
        "-ac",
        str(channels),
        "-ar",
        str(sr),
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        err_msg = res.stderr.decode("utf-8", errors="replace").strip()
        if "does not contain any stream" in err_msg.lower() or "output file does not contain" in err_msg.lower():
            raise RuntimeError(f"O arquivo '{path.name}' não possui faixa de áudio para análise.")
        raise RuntimeError(f"Erro ao decodificar '{path.name}' com ffmpeg: {err_msg or res.returncode}")

    raw = res.stdout
    frame_bytes = 4 * channels
    usable = (len(raw) // frame_bytes) * frame_bytes
    if usable == 0:
        raise RuntimeError(f"O arquivo '{path.name}' não contém amostras de áudio válidas.")

    pcm = np.frombuffer(raw[:usable], dtype="<f4").reshape(-1, channels).copy()
    np.nan_to_num(pcm, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    has_video = _probe_has_video(path)

    return LoadedAudio(
        path=path,
        sample_rate=sr,
        channels=channels,
        pcm=np.ascontiguousarray(pcm, dtype=np.float32),
        has_video=has_video,
    )


def load_audio_file(file_path: Path | str, default_sample_rate: int = 44100) -> LoadedAudio:
    """Carrega um arquivo de áudio (.wav, .mp3, etc.) em float32 normalizado."""
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de áudio não encontrado: {path}")

    if path.suffix.lower() == ".wav":
        try:
            return _load_wav_native(path)
        except Exception:
            # Fallback para WAV comprimido (ADPCM, 24-bit extensível, etc.)
            return _load_via_ffmpeg(path, default_sample_rate=default_sample_rate)

    return _load_via_ffmpeg(path, default_sample_rate=default_sample_rate)


def format_timestamp(seconds: float) -> str:
    """Formata tempo em segundos como MM:SS (ou H:MM:SS se >= 1h)."""
    if not math.isfinite(seconds) or seconds < 0.0:
        seconds = 0.0
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


class AudioFilePlayer:
    """Player de áudio em tempo real com acesso sincronizado à janela instantânea."""

    def __init__(
        self,
        audio: LoadedAudio,
        volume: float = 0.85,
        loop: bool = False,
        chunk_frames: int = 1024,
        enable_audio_output: bool = True,
    ) -> None:
        self.audio = audio
        self.chunk_frames = max(256, int(chunk_frames))
        self.enable_audio_output = bool(enable_audio_output)

        self._lock = threading.Lock()
        self._volume = float(np.clip(volume, 0.0, 1.0))
        self._loop = bool(loop)

        self._playing = False
        self._finished = False
        self._position_sample = 0
        self._anchor_sample = 0
        self._anchor_time = 0.0
        self._written_samples = 0

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._pa = None
        self._pa_stream = None
        self.last_error: Optional[str] = None

    @property
    def sample_rate(self) -> int:
        return self.audio.sample_rate

    @property
    def duration_sec(self) -> float:
        return self.audio.duration_sec

    @property
    def n_frames(self) -> int:
        return self.audio.n_frames

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def finished(self) -> bool:
        with self._lock:
            return self._finished

    @property
    def volume(self) -> float:
        with self._lock:
            return self._volume

    @volume.setter
    def volume(self, value: float) -> None:
        with self._lock:
            self._volume = float(np.clip(value, 0.0, 1.0))

    @property
    def loop(self) -> bool:
        with self._lock:
            return self._loop

    @loop.setter
    def loop(self, enabled: bool) -> None:
        with self._lock:
            new_loop = bool(enabled)
            if new_loop != self._loop and self._playing and self.n_frames > 0:
                # Re-ancora na posição modular atual preservando a folga exata do buffer
                now = time.monotonic()
                elapsed = max(0.0, now - self._anchor_time)
                unwrapped = self._anchor_sample + int(elapsed * self.sample_rate)
                ahead = max(0, self._written_samples - unwrapped)
                cur = unwrapped % self.n_frames if self._loop else min(unwrapped, self.n_frames)
                self._anchor_sample = cur
                self._anchor_time = now
                self._written_samples = cur + ahead
            self._loop = new_loop

    @property
    def position_sample(self) -> int:
        with self._lock:
            return self._current_position_unlocked()

    @property
    def position_sec(self) -> float:
        return self.position_sample / max(1, self.sample_rate)

    def _current_position_unlocked(self) -> int:
        if self.n_frames <= 0:
            return 0
        if not self._playing:
            return max(0, min(self._position_sample, self.n_frames))

        elapsed = max(0.0, time.monotonic() - self._anchor_time)
        delta_samples = int(elapsed * self.sample_rate)
        pos = self._anchor_sample + delta_samples

        if self._loop:
            return pos % self.n_frames

        if pos >= self.n_frames:
            return self.n_frames
        return min(pos, max(self._anchor_sample, self._written_samples))

    def _detect_output_backend(self) -> str:
        if not self.enable_audio_output:
            return "silent"
        if shutil.which("pacat") is not None and _has_pulse_daemon():
            return "pacat"
        try:
            import pyaudio  # type: ignore  # noqa: F401

            return "pyaudio"
        except Exception:
            return "silent"

    def play(self) -> None:
        """Inicia ou retoma a reprodução a partir da posição atual."""
        if self.n_frames <= 0:
            return

        with self._lock:
            if self._playing:
                return
            if self._position_sample >= self.n_frames:
                self._position_sample = 0
            start_pos = self._position_sample
            self._anchor_sample = start_pos
            self._written_samples = start_pos
            self._anchor_time = time.monotonic()
            self._playing = True
            self._finished = False
            self.last_error = None

        self._stop_event.clear()
        backend = self._detect_output_backend()
        self._thread = threading.Thread(
            target=self._playback_loop,
            args=(backend, start_pos),
            name="AudioFilePlayerThread",
            daemon=True,
        )
        self._thread.start()

    def pause(self) -> None:
        """Pausa a reprodução preservando exatamente o instante atual."""
        with self._lock:
            if not self._playing:
                return
            self._position_sample = self._current_position_unlocked()
            self._playing = False
        self._stop_backend()

    def stop(self) -> None:
        """Para a reprodução e retorna ao início da faixa."""
        with self._lock:
            self._playing = False
            self._finished = False
            self._position_sample = 0
            self._anchor_sample = 0
            self._written_samples = 0
        self._stop_backend()

    def seek_sample(self, sample_idx: int) -> None:
        """Salta para um índice de amostra específico (mantendo estado play/pause)."""
        clamped = max(0, min(int(sample_idx), max(0, self.n_frames - 1)))
        was_playing = self.is_playing
        if was_playing:
            self.pause()
        with self._lock:
            self._position_sample = clamped
            self._anchor_sample = clamped
            self._written_samples = clamped
            self._finished = False
        if was_playing:
            self.play()

    def seek_seconds(self, seconds: float) -> None:
        """Salta para um instante em segundos."""
        self.seek_sample(int(round(max(0.0, seconds) * self.sample_rate)))

    def get_window_at(self, center_sample: int, n_samples: int) -> np.ndarray:
        """Retorna janela instantânea mono (float64) centrada em `center_sample`."""
        return self.audio.get_mono_window(center_sample, n_samples)

    def get_window(self, n_samples: int) -> tuple[np.ndarray, int]:
        """Retorna (janela_instantanea_mono, posicao_atual_em_amostras)."""
        pos = self.position_sample
        return self.get_window_at(pos, n_samples), pos

    def _playback_loop(self, backend: str, start_pos: int) -> None:
        try:
            if backend == "pacat":
                self._run_pacat_loop(start_pos)
            elif backend == "pyaudio":
                self._run_pyaudio_loop(start_pos)
            else:
                self._run_silent_loop(start_pos)
        except Exception as exc:
            if not self._stop_event.is_set():
                self.last_error = f"Erro na reprodução de áudio: {exc}"
        finally:
            reached_end = False
            with self._lock:
                if not self._stop_event.is_set() and self._playing:
                    # Terminou naturalmente (não foi pausado/seekado)
                    self._position_sample = self.n_frames
                    self._playing = False
                    self._finished = True
                    reached_end = True
            if reached_end:
                self._cleanup_handles()

    def _next_chunk(self, cursor: int) -> tuple[Optional[np.ndarray], int]:
        """Retorna próximo bloco float32 (scaled pelo volume) e novo cursor."""
        if cursor >= self.n_frames:
            if self.loop and self.n_frames > 0:
                cursor = 0
            else:
                return None, cursor

        end = min(cursor + self.chunk_frames, self.n_frames)
        chunk = self.audio.pcm[cursor:end]
        vol = self.volume
        if vol < 0.999:
            chunk = chunk * np.float32(vol)
        return np.ascontiguousarray(chunk, dtype="<f4"), end

    def _run_pacat_loop(self, start_pos: int) -> None:
        if self._stop_event.is_set():
            return
        latency_ms = max(25, min(60, round((self.chunk_frames / self.sample_rate) * 1000 * 1.5)))
        cmd = [
            "pacat",
            "--playback",
            "--raw",
            "--format=float32le",
            f"--rate={self.sample_rate}",
            f"--channels={self.audio.channels}",
            f"--latency-msec={latency_ms}",
            "--client-name=SoundAnalyzer",
            f"--stream-name={self.audio.path.name}",
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self._proc = proc
        if proc.stdin is None:
            return

        cursor = start_pos
        with self._lock:
            self._anchor_time = time.monotonic()

        try:
            while not self._stop_event.is_set():
                chunk, next_cursor = self._next_chunk(cursor)
                if chunk is None:
                    break
                proc.stdin.write(chunk.tobytes())
                cursor = next_cursor
                with self._lock:
                    self._written_samples += chunk.shape[0]

            if not self._stop_event.is_set():
                # Fecha stdin e aguarda o pequeno buffer de saída terminar de soar
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                while not self._stop_event.is_set() and proc.poll() is None:
                    time.sleep(0.02)
        except (BrokenPipeError, ValueError, OSError):
            if not self._stop_event.is_set():
                raise
        finally:
            self._cleanup_handles()

    def _run_pyaudio_loop(self, start_pos: int) -> None:
        if self._stop_event.is_set():
            return
        import pyaudio  # type: ignore

        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paFloat32,
            channels=self.audio.channels,
            rate=self.sample_rate,
            output=True,
            frames_per_buffer=self.chunk_frames,
        )
        self._pa = pa
        self._pa_stream = stream

        cursor = start_pos
        with self._lock:
            self._anchor_time = time.monotonic()

        try:
            while not self._stop_event.is_set():
                chunk, next_cursor = self._next_chunk(cursor)
                if chunk is None:
                    break
                stream.write(chunk.tobytes())
                cursor = next_cursor
                with self._lock:
                    self._written_samples += chunk.shape[0]
        finally:
            self._cleanup_handles()

    def _run_silent_loop(self, start_pos: int) -> None:
        """Avança o relógio de reprodução em tempo real sem hardware de saída."""
        cursor = start_pos
        with self._lock:
            self._anchor_time = time.monotonic()

        step_sec = self.chunk_frames / max(1, self.sample_rate)
        while not self._stop_event.is_set():
            chunk, next_cursor = self._next_chunk(cursor)
            if chunk is None:
                break
            cursor = next_cursor
            with self._lock:
                self._written_samples += chunk.shape[0]
            self._stop_event.wait(step_sec)

    def _cleanup_handles(self) -> None:
        proc = self._proc
        if proc is not None:
            self._proc = None
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        stream = self._pa_stream
        if stream is not None:
            self._pa_stream = None
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass

        pa = self._pa
        if pa is not None:
            self._pa = None
            try:
                pa.terminate()
            except Exception:
                pass

    def _stop_backend(self) -> None:
        self._stop_event.set()
        self._cleanup_handles()
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(timeout=0.6)
        self._thread = None

    def close(self) -> None:
        """Libera recursos e encerra qualquer reprodução ativa."""
        with self._lock:
            self._playing = False
        self._stop_backend()
