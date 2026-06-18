# latinx-inference

Public inference code for LatinX, a multilingual voice-preserving text-to-speech model for cascaded speech-to-speech translation research.

LatinX generates 16 kHz speech from text and a language code, with optional reference audio conditioning for voice preservation. The inference pipeline includes text normalization with number-to-text expansion, grapheme-to-phoneme conversion, an autoregressive acoustic token decoder, a VQ acoustic autoencoder, and a HiFi-GAN vocoder.

Supported language codes:

- `pt` — Portuguese
- `en` — English
- `es` — Spanish
- `fr` — French
- `it` — Italian
- `ro` — Romanian

## Install

The inference code has been tested with Python 3.10, 3.11, 3.12, and 3.13. Create and activate a clean virtual environment, then install the runtime requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Windows prerequisites: FFmpeg shared libraries

On Windows, TorchCodec/Torchaudio may require the FFmpeg dynamic libraries (`.dll` files) when saving or loading audio. The common static or `essentials` FFmpeg builds are not enough for this path.

1. Download the **Release Full Shared** build, such as `ffmpeg-release-full-shared.7z`, from [Gyan.dev](https://www.gyan.dev/ffmpeg/builds/).
2. Extract it to a stable directory, for example `C:\ffmpeg` or `C:\ffmpeg_shared`.
3. Point `FFMPEG_SHARED_PATH` to the extracted `bin` directory that contains the FFmpeg `.dll` files, or to the FFmpeg installation root:

```bat
set FFMPEG_SHARED_PATH=C:\ffmpeg_shared\bin
python scripts\run_inference.py --text "Olá, este é um teste curto." --lang pt --output-dir inference_outputs
```

For Git Bash on Windows, quote the value and prefer forward slashes or the `/c/...` form:

```bash
export FFMPEG_SHARED_PATH='C:/ffmpeg_shared/bin'
# or
export FFMPEG_SHARED_PATH='/c/ffmpeg_shared/bin'
python scripts/run_inference.py --text "Olá, este é um teste curto." --lang pt --output-dir inference_outputs
```

The inference script also checks common locations such as `C:\ffmpeg_shared\bin`, `C:\ffmpeg\bin`, `%USERPROFILE%\ffmpeg_shared\bin`, and `%USERPROFILE%\ffmpeg\bin` automatically. It only accepts directories that look like a shared FFmpeg build with DLLs such as `avcodec*.dll`, `avformat*.dll`, and `avutil*.dll`; a static/`essentials` directory with only `ffmpeg.exe` is skipped.

### GPU installation notes

The pinned requirements are a CPU/simple-install baseline. For Windows or Linux GPU inference, install the `torch`, `torchaudio`, and `torchvision` versions that match your installed NVIDIA driver/CUDA runtime using the official PyTorch installation selector, then install the remaining requirements.

Flash Attention is optional. If your CUDA/PyTorch environment supports it, install it after the base requirements:

```bash
pip install flash-attn==2.8.3.post1 --no-build-isolation
```

## Run inference

The runtime automatically resolves the public checkpoints from the Hugging Face model repository `LuisChary/LatinX-TTS` when they are not already cached.

Minimal example:

```bash
python scripts/run_inference.py \
  --text "Olá, este é um teste curto de síntese de fala." \
  --lang pt \
  --output-dir inference_outputs
```

Multiple languages:

```bash
python scripts/run_inference.py \
  --text "Olá, este é um teste curto de síntese de fala." --lang pt \
  --text "Hello, this is a short speech synthesis test." --lang en \
  --text "Hola, esta es una prueba corta de síntesis de voz." --lang es \
  --text "Bonjour, ceci est un court test de synthèse vocale." --lang fr \
  --text "Ciao, questo è un breve test di sintesi vocale." --lang it \
  --text "Bună, acesta este un scurt test de sinteză vocală." --lang ro \
  --output-dir inference_outputs \
  --seed 1234
```

With conditioning/reference audio:

```bash
python scripts/run_inference.py \
  --text "Olá, este é um teste curto de síntese de fala." \
  --lang pt \
  --cond-audio-path /path/to/reference_audio.wav \
  --output-dir inference_outputs
```

Generated files are written as `output_0.wav`, `output_1.wav`, etc. inside the output directory.

## Troubleshooting

### Windows: `torchcodec_core*.dll` or FFmpeg load errors

If audio saving/loading fails on Windows with an error similar to:

```text
OSError: Could not load ... torchcodec_core4.dll
```

install the FFmpeg **Release Full Shared** build and set `FFMPEG_SHARED_PATH` to the extracted `bin` directory before running inference:

```bat
set FFMPEG_SHARED_PATH=C:\ffmpeg_shared\bin
python scripts\run_inference.py --text "Olá, este é um teste curto." --lang pt --output-dir inference_outputs
```

The relevant directory is the one containing FFmpeg `.dll` files, not only `ffmpeg.exe`.

## Known limitations

- LatinX was trained and aligned primarily for conditional generation. Using a reference audio with `--cond-audio-path` is recommended for voice-preserving use and may be more stable than unconditioned generation.
- Unconditioned generation is useful for quick tests, but it can be more prone to repetitions or unstable outputs.
- The current script targets short utterances. It does not implement long-form sentence splitting, chunking, crossfading, or concatenation.
- Compatibility statements are based on observed tests, not a guarantee for every PyTorch/CUDA/driver combination.

## Text normalization

Input text is normalized before phoneme prediction. Numeric values are expanded with the bundled `src/num_to_text` rules, for example:

- `Tenho 2 testes e 87%.` -> `Tenho dois testes e oitenta e sete por cento.`
- `I have 2 tests and 87%.` -> `I have two tests and eighty seven percent.`

## Responsible use

LatinX can synthesize speech conditioned on a reference voice. Use it only with appropriate consent and for lawful, ethical, non-deceptive purposes. Do not use this repository or the associated model weights for impersonation, fraud, harassment, misinformation, or any other harmful voice-cloning scenario.

## License

This repository, including code and model-weight usage, is released under the Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC 4.0). See `LICENSE` for details.

## Citation

If you use this repository or the LatinX model in academic work, please cite:

```bibtex
@misc{chary2025latinx,
  title={LatinX: Aligning a Multilingual TTS Model with Direct Preference Optimization},
  author={Luis Felipe Chary and Miguel Arjona Ramirez},
  year={2025},
  eprint={2509.05863},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2509.05863}
}
```

## Additional documentation

Operational details for artifact layout, validation commands, and the Hugging Face model card draft live under `docs/`.
