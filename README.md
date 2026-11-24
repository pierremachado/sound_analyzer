# Sound Analyzer — Osciloscópio Digital & Analisador FFT

Projeto portado e adaptado de `pbl2-pds/tools/octave/uart_oscilloscope.m` e suas dependências para **Python + PySide6 + NumPy**, substituindo a comunicação serial com o Arduino/ATmega2560 pela captura em tempo real do **microfone** (ou do **monitor de áudio do sistema** no PipeWire/PulseAudio) e pela análise de arquivos de áudio/vídeo.

## Recursos

- **Forma de Onda em Tempo Real (Qt6 QPainter ~33 FPS)**:
  - Alinhamento automático por **Trigger Auto com histerese** (`detect_signal_trigger`).
  - Controles de **Janela (Zoom)** e **Pan/Scroll** funcionando ao vivo ou com o sinal pausado.
  - Alerta visual de **Clipping** quando o sinal atinge `±1.0`.
- **Espectro de Magnitude FFT em Tempo Real (dBFS)**:
  - Janela de Hann + espectro unilateral normalizado (`0 dBFS` = senoide de escala cheia) com **interpolação parabólica sub-bin** para precisão de frequência.
  - Modos de visualização: `0–2 kHz`, `0–5 kHz`, `0–10 kHz`, `0–Nyquist` e **Escala Logarítmica (`20 Hz – 20 kHz`)**.
  - **Toggles independentes de marcação no espectro**: `Mostrar Pico` (pico dominante FFT) e `Mostrar Nota` (nota musical monofônica + harmônicos).
  - **Detecção Opcional de Acordes / Polifonia** (`estimate_chord_notes`): identifica notas individuais simultâneas com oitava e nome do acorde (ex.: `C4 + E4 + G4 (C)`), ocultando automaticamente a marcação monofônica no espectro enquanto ativa.
  - **Perfis de Desempenho Modulares (`Modo: Completo | Leve (Laptop) | Só FFT`)**: pipeline sob demanda (`src/analysis/pipeline.py`) que pula análises pesadas desativadas (pitch harmônico, acordes, ACF e até forma de onda), reduz bloco FFT para `2048 am.` e taxa de atualização para `20 FPS` com *antialiasing* desligado — ideal para laptops modestos.
  - **Peak Hold** (envelope de picos) com botão de reset.
- **Janela de Espectrograma STFT (Tempo × Frequência × dBFS)**:
  - Aberta pelo botão `Espectrograma (STFT)`, menu de contexto (botão direito) ou pela flag `--spectrogram` (`--stft`).
  - **Modo Ao Vivo (Microfone / Monitor do Sistema)**: espectrograma deslizante em tempo real com histórico configurável (`5 s`, `10 s`, `20 s`, `30 s`).
  - **Modo Áudio e Vídeo**: calcula o espectrograma STFT da faixa completa (ou janela móvel `Seguir`), com **cursor sincronizado (playhead)** e **clique/arraste para navegar (seek)** diretamente sobre o espectrograma.
  - Controles dedicados de **Janela STFT (`512`–`4096`)**, **Faixa Linear ou Log (`20 Hz–20 kHz`)**, **Paleta de Cores (`Inferno`, `Viridis`, `Magma`, `Ciano`, `Cinza`)**, **Piso dB**, **Fixar no Topo**, mira de inspeção `(t, f, dBFS)` e exportação em PNG.
- **Telemetria de Áudio**:
  - **Nota Musical via Harmônicas** (`estimate_harmonic_pitch`) com desvio em *cents* (`A4 = 440 Hz`) e marcação visual dos harmônicos no espectro — identifica corretamente notas graves mesmo quando o pico FFT dominante cai no 2º, 3º ou 4º harmônico (ou quando a fundamental está atenuada).
  - **Notas de Acorde** (`ACORDE (NOTAS)`) quando o modo polifônico opcional está ativo.
  - Pico FFT + frequência fundamental e período via **autocorrelação normalizada por FFT**.
  - Nível **RMS (dBFS)**, **Pico (dBFS)**, **Crest Factor (dB)**, **DC Offset**, **ZCR (Hz)** e **Centróide Espectral (Hz)**.
- **Fontes de Áudio & Player de Áudio/Vídeo**:
  - **PipeWire / PulseAudio (`parec`)** em thread dedicada com *ring buffer* contínuo (permite escolher **Microfone Padrão**, **Monitor do Sistema / Áudio do PC** ou dispositivos individuais).
  - **Player de Áudio e Vídeo Integrado**: suporta os principais formatos de áudio (`.wav`, `.mp3`, `.flac`, `.ogg`, `.opus`, `.m4a`, `.aac`, `.wma`, `.aiff`, `.alac`, `.caf`, etc.) e vídeo (`.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`, `.m4v`, `.wmv`, `.flv`, `.ts`, `.ogv`, etc.). Abra pelo botão `Abrir Áudio/Vídeo...`, arrastando o arquivo para a janela ou passando o caminho via terminal.
  - **Miniplayer de Vídeo Acoplável + Picture-in-Picture (PiP)**: ao abrir um vídeo, renderiza via `QVideoSink` + `QPainter` dentro de um `QDockWidget` dedicado aos gráficos — arrastável livremente para **Esquerda**, **Direita**, **Topo** ou **janela solta PiP sempre no topo**, além de botões rápidos (`←`, `↑`, `→`, `PiP`, `×`) e sincronia exata com a **FFT instantânea** do áudio.
  - Fallback nativo via **PyAudio** / **sounddevice** caso PipeWire/PulseAudio não esteja ativo.
- **Captura e Salvamento (`CAPTURAR E SALVAR`)**:
  - Salva automaticamente `.wav` (PCM 16-bit) e `.mat` (compatível com Octave/MATLAB) em `data/`, além do screenshot `_osc.png` em `outputs/`.

## Como Executar

### Osciloscópio + FFT em Tempo Real (Microfone, Áudio ou Vídeo)

```bash
python3 sound_oscilloscope.py
# Modo leve para notebooks mais fracos (2048 amostras, 20 FPS, nota/acordes/ACF desativados):
python3 sound_oscilloscope.py --lite
# Modo ultra leve (apenas espectro FFT, oculta forma de onda):
python3 sound_oscilloscope.py --fft-only
# Personalizar bloco FFT e FPS:
python3 sound_oscilloscope.py --lite --fft-size 2048 --fps 15
# Abrir já com a janela de Espectrograma STFT aberta:
python3 sound_oscilloscope.py --spectrogram
# Ou abrir diretamente um arquivo de áudio/vídeo no modo player (com ou sem --spectrogram):
python3 sound_oscilloscope.py /caminho/para/musica.mp3 --spectrogram
python3 sound_oscilloscope.py /caminho/para/video.mp4 --spectrogram
```

### Captura Rápida via Terminal (equivalente ao `uart_capture.m`)

```bash
python3 sound_capture.py --list-devices
python3 sound_capture.py --duration 1.0 --plot
```

### Testes Automatizados

```bash
QT_QPA_PLATFORM=offscreen python3 tests/test_oscilloscope.py
```

## Estrutura do Projeto (Mapeamento do Original em Octave)

| Original (`pbl2-pds/tools/octave`) | Novo (`sound_analyzer`) | Função |
|---|---|---|
| `uart_oscilloscope.m` | `sound_oscilloscope.py` | Interface em tempo real (Onda + FFT + Telemetria + Controles) |
| `uart_capture.m` | `sound_capture.py` | Captura de bloco e salvamento automático (`.wav` + `.mat`) |
| `serial(...)` | `src/audio/stream.py` | Stream contínuo de áudio com ring buffer (`parec` / `pyaudio`) |
| `src/triggering/detectSignalTrigger.m` | `src/triggering/trigger.py` | Trigger automático com histerese adaptado para `[-1, 1]` |
| `src/triggering/estimateSignalPeriod.m` | `src/triggering/period.py` | Estimativa de fundamental via autocorrelação FFT + cruzamentos |
| `src/spectral/computeOscilloscopeSpectrum.m` | `src/spectral/spectrum.py` | FFT unilateral com Hann, dBFS e interpolação parabólica |
| *(Novo)* | `src/spectral/harmonic_pitch.py` | Nota musical monofônica por série harmônica (FFT) |
| *(Novo)* | `src/spectral/chord_detector.py` | Detecção polifônica opcional de notas individuais e acordes |
| *(Novo)* | `src/analysis/pipeline.py` | Pipeline modular sob demanda e perfis (`Completo`, `Leve`, `Só FFT`) |
| `src/conditioning/*` | `src/metrics/audio_metrics.py` | RMS/Pico dBFS, Crest Factor, ZCR, Clipping e Nota Musical |
| `tests/testOscilloscope.m` | `tests/test_oscilloscope.py` | Testes unitários de DSP, acordes, salvamento e GUI offscreen |
