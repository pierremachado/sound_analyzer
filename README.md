# Sound Analyzer Mini (`fft-only`)

Versão enxuta em miniatura do **Sound Analyzer** em **Python + PySide6 + NumPy**, focada exclusivamente em:

- **Forma de Onda (Soundwave)** em tempo real com alinhamento por trigger automático e alerta de clipping.
- **Espectro de Magnitude FFT (dBFS)** com janela de Hann, faixas lineares (`0–2 kHz`, `0–5 kHz`, `0–10 kHz`, `0–Nyquist`) e **escala logarítmica (`20 Hz–20 kHz`)**.
- **Detecção de Pico FFT** (opcional na interface via `Detectar Pico` ou flag `--no-peak`), com interpolação parabólica sub-bin.
- **Telemetria Básica** compacta: Pico FFT (Hz / dBFS), resolução espectral (`fs`, `N`, `df`), RMS (dBFS), Pico (dBFS), `Vpp`, estado do trigger e clipping.
- **Gerenciamento de Entrada**: troca ao vivo entre **Microfone Padrão**, **Monitor do Sistema / Áudio do PC** (PipeWire/PulseAudio) e dispositivos individuais (com fallback PyAudio/sounddevice), botão `Atualizar` e `Pausar/Continuar`.

Módulos pesados/extras (reconhecimento de notas, acordes, autocorrelação/ACF, player de áudio/vídeo, PiP, docks e exportação `.wav`/`.mat`) foram removidos desta branch.

## Como Executar

As opções de desempenho (**FPS**, **Antialiasing** e **Quantidade de Amostras**) são definidas via flags de linha de comando antes de abrir a interface:

```bash
# Padrão (30 FPS, 2048 amostras, antialiasing desativado)
python3 sound_oscilloscope.py

# Exemplo customizado (60 FPS, 4096 amostras, antialiasing ativado)
python3 sound_oscilloscope.py --fps 60 --samples 4096 --antialiasing

# Ultra leve (15 FPS, 1024 amostras, sem antialiasing, iniciando sem pico)
python3 sound_oscilloscope.py --fps 15 --samples 1024 --no-antialiasing --no-peak

# Listar entradas disponíveis (microfones / monitor do sistema) e selecionar uma
python3 sound_oscilloscope.py --list-devices
python3 sound_oscilloscope.py --device-index 1 --fps 60 --samples 2048
```

### Flags Disponíveis

| Flag | Padrão | Descrição |
|---|---|---|
| `--fps INT` | `30` | Taxa alvo de atualização da interface em FPS (`5`–`240`) |
| `--samples INT` / `--fft-size INT` | `2048` | Quantidade de amostras por bloco FFT/Onda (`256`–`32768`) |
| `--antialiasing` / `--no-antialiasing` | `--no-antialiasing` | Ativa ou desativa antialiasing na renderização |
| `--rate INT` / `--sample-rate INT` | `44100` | Taxa de amostragem de captura em Hz |
| `--device-index INT` | `0` | Índice inicial da entrada de áudio (`--list-devices`) |
| `--list-devices` | — | Lista microfones, monitores do sistema e dispositivos e encerra |
| `--no-peak` | ativo | Inicia com a detecção de pico FFT desativada |

## Testes Automatizados

```bash
QT_QPA_PLATFORM=offscreen python3 tests/test_oscilloscope.py
```

## Estrutura da Branch `fft-only`

```text
sound_oscilloscope.py          # App compacto (UI em miniatura + CLI flags)
src/
├── audio/stream.py            # Captura em tempo real (parec / pyaudio / sounddevice)
├── metrics/audio_metrics.py   # Telemetria básica (RMS, Pico, Vpp, DC, Clipping)
├── spectral/spectrum.py       # FFT unilateral com Hann, dBFS e pico sub-bin
├── triggering/trigger.py      # Trigger automático com histerese
└── ui/plots.py                # Widgets QPainter leves (Waveform + Spectrum)
tests/test_oscilloscope.py     # Testes unitários e GUI offscreen
```
