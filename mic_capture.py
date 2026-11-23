#!/usr/bin/env python3
"""MIC_CAPTURE - Captura de bloco de amostras de áudio do microfone e salvamento.

Portado e adaptado de `uart_capture.m` (pbl2-pds/tools/octave).

Uso autônomo no terminal:
  python3 mic_capture.py
  python3 mic_capture.py --duration 1.0 --rate 44100 --plot

Uso integrado (importado pelo `mic_oscilloscope.py`):
  save_audio_capture(samples, sample_rate, data_dir=...)
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time
import wave
from typing import Optional
import numpy as np

from src.audio import AudioInputStream, AudioSource, list_audio_inputs
from src.metrics import compute_audio_metrics, frequency_to_musical_note
from src.spectral import compute_oscilloscope_spectrum, estimate_harmonic_pitch
from src.triggering import detect_signal_trigger, estimate_signal_period


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data"


def save_audio_capture(
    samples: np.ndarray,
    sampling_frequency: float,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    source_label: str = "",
) -> dict[str, Path]:
    """Salva captura em `.wav` (PCM 16-bit), `.mat` (se scipy disponível) e `.npz`.

    Retorna dicionário com os caminhos gerados (`wav`, `mat`/`npz`, `stem`).
    """
    arr = np.asarray(samples, dtype=np.float64).ravel()
    fs = float(sampling_frequency)

    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    base_name = f"sample_{stamp}"

    trig = detect_signal_trigger(arr)
    per = estimate_signal_period(arr, fs, trig)
    spec = compute_oscilloscope_spectrum(arr, fs)
    pitch = estimate_harmonic_pitch(arr, fs)
    metrics = compute_audio_metrics(arr, fs)
    note = frequency_to_musical_note(pitch.fundamental_hz)

    saved: dict[str, Path] = {}

    # 1. Arquivo WAV PCM 16-bit (reproduzível em qualquer player ou DAW)
    wav_path = out_dir / f"{base_name}.wav"
    pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(round(fs)))
        wf.writeframes(pcm16.tobytes())
    saved["wav"] = wav_path

    payload = {
        "samples": arr,
        "sampling_frequency": np.float64(fs),
        "sample_amount": np.int64(arr.size),
        "peak_frequency": np.float64(spec.peak_frequency),
        "peak_dbfs": np.float64(spec.peak_dbfs),
        "harmonic_fundamental_hz": np.float64(pitch.fundamental_hz),
        "harmonic_count": np.int64(pitch.harmonic_count),
        "fundamental_frequency": np.float64(per.freq_hz),
        "period_samples": np.float64(per.period_samples),
        "period_sec": np.float64(per.period_sec),
        "rms_dbfs": np.float64(metrics.rms_dbfs),
        "signal_peak_dbfs": np.float64(metrics.peak_dbfs),
        "crest_factor_db": np.float64(metrics.crest_factor_db),
        "spectral_centroid_hz": np.float64(spec.spectral_centroid_hz),
        "note_name": note.note_name,
        "source_label": source_label,
    }

    # 2. Arquivo .mat compatível com MATLAB/Octave (quando scipy está disponível)
    try:
        from scipy.io import savemat  # type: ignore

        mat_path = out_dir / f"{base_name}.mat"
        savemat(str(mat_path), payload)
        saved["mat"] = mat_path
    except Exception:
        npz_path = out_dir / f"{base_name}.npz"
        np.savez(str(npz_path), **payload)
        saved["npz"] = npz_path

    return saved


def capture_audio_block(
    sampling_frequency: int = 44100,
    sample_amount: int = 8192,
    source: Optional[AudioSource] = None,
    auto_save: bool = True,
    show_plot: bool = False,
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> tuple[np.ndarray, float, dict[str, Path]]:
    """Captura um bloco contínuo de áudio do microfone, imprime métricas e salva."""
    stream = AudioInputStream(
        source=source,
        sample_rate=sampling_frequency,
        buffer_size=max(sample_amount, 4096),
        chunk_size=min(1024, max(256, sample_amount // 4)),
    )

    timeout_sec = max(3.0, (sample_amount / sampling_frequency) * 3.0 + 1.5)
    print(f"Capturando {sample_amount} amostras ({sample_amount / sampling_frequency:.3f} s) de: {stream.source.label}...")

    with stream:
        t0 = time.monotonic()
        while stream.total_samples < sample_amount:
            if stream.last_error:
                raise RuntimeError(stream.last_error)
            if (time.monotonic() - t0) > timeout_sec:
                raise TimeoutError("Timeout aguardando amostras do microfone.")
            time.sleep(0.01)
        samples, _ = stream.get_latest(sample_amount)

    trig = detect_signal_trigger(samples)
    per = estimate_signal_period(samples, sampling_frequency, trig)
    spec = compute_oscilloscope_spectrum(samples, sampling_frequency)
    pitch = estimate_harmonic_pitch(samples, sampling_frequency)
    metrics = compute_audio_metrics(samples, sampling_frequency)
    note = frequency_to_musical_note(pitch.fundamental_hz)

    note_txt = (
        f"{note.formatted} (f0 = {pitch.fundamental_hz:.2f} Hz, {pitch.harmonic_count} harm.)"
        if pitch.valid and note.valid
        else "sem nota tonal"
    )
    peak_txt = f"{spec.peak_frequency:.2f} Hz ({spec.peak_dbfs:+.1f} dBFS)" if np.isfinite(spec.peak_frequency) else "sem componente AC"
    fund_txt = f"{per.freq_hz:.2f} Hz (T = {per.period_sec * 1e3:.2f} ms)" if per.is_periodic else "aperiódico / silêncio"

    print(f"Leitura concluída! Nota (harmônicos): {note_txt}")
    print(f"  Pico FFT    : {peak_txt}")
    print(f"  ACF         : {fund_txt}")
    print(f"  Nível       : RMS = {metrics.rms_dbfs:.1f} dBFS | Pico = {metrics.peak_dbfs:.1f} dBFS | Crest = {metrics.crest_factor_db:.1f} dB")

    saved: dict[str, Path] = {}
    if auto_save:
        saved = save_audio_capture(
            samples,
            sampling_frequency,
            data_dir=data_dir,
            source_label=stream.source.label,
        )
        for kind, path in saved.items():
            print(f"  Salvo ({kind}): {path}")

    if show_plot:
        import matplotlib.pyplot as plt

        t_ms = np.arange(samples.size) * (1000.0 / sampling_frequency)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        ax1.plot(t_ms, samples, color="#0D4CD9", linewidth=1.0)
        ax1.set_title("Forma de Onda Capturada")
        ax1.set_xlabel("Tempo (ms)")
        ax1.set_ylabel("Amplitude")
        ax1.set_ylim(-1.05, 1.05)
        ax1.grid(True, alpha=0.4)

        ax2.plot(spec.freq_axis, spec.mag_dbfs, color="#0D4CD9", linewidth=1.0)
        if np.isfinite(spec.peak_frequency):
            ax2.plot(spec.peak_frequency, spec.peak_dbfs, "ro", markersize=6)
        ax2.set_title("Espectro de Magnitude (FFT)")
        ax2.set_xlabel("Frequência (Hz)")
        ax2.set_ylabel("Magnitude (dBFS)")
        ax2.set_xlim(0, min(5000.0, sampling_frequency / 2.0))
        ax2.set_ylim(-120, 5)
        ax2.grid(True, alpha=0.4)

        fig.tight_layout()
        plt.show()

    return samples, float(sampling_frequency), saved


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Captura um bloco de áudio do microfone e calcula FFT/métricas.")
    parser.add_argument("--rate", type=int, default=44100, help="Taxa de amostragem em Hz (padrão: 44100).")
    parser.add_argument("--samples", type=int, default=0, help="Quantidade de amostras (sobrepõe --duration se > 0).")
    parser.add_argument("--duration", type=float, default=0.5, help="Duração em segundos se --samples não for informado (padrão: 0.5).")
    parser.add_argument("--list-devices", action="store_true", help="Lista as entradas de áudio disponíveis e encerra.")
    parser.add_argument("--device-index", type=int, default=0, help="Índice da fonte na lista de --list-devices (padrão: 0).")
    parser.add_argument("--no-save", action="store_true", help="Não salva arquivos em data/.")
    parser.add_argument("--plot", action="store_true", help="Exibe gráfico matplotlib após a captura.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    sources = list_audio_inputs()

    if args.list_devices:
        if not sources:
            print("Nenhuma entrada de áudio encontrada.")
            return
        for idx, src in enumerate(sources):
            print(f"[{idx}] {src.label}  (backend={src.backend}, device={src.device})")
        return

    if not sources:
        raise SystemExit("Erro: nenhuma fonte de áudio disponível.")

    dev_idx = max(0, min(args.device_index, len(sources) - 1))
    n_samples = args.samples if args.samples > 0 else max(1024, int(round(args.rate * args.duration)))

    capture_audio_block(
        sampling_frequency=args.rate,
        sample_amount=n_samples,
        source=sources[dev_idx],
        auto_save=not args.no_save,
        show_plot=args.plot,
    )


if __name__ == "__main__":
    main()
