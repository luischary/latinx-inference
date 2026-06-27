# LatinX inference validation and release notes

This document keeps operational validation details out of the main README. End users usually only need the install and inference examples from `README.md`; maintainers can use this file before publishing or updating a release.

## Artifact repository

The default model repository is `LuisChary/LatinX-TTS`. Runtime code resolves artifacts through `models/latinx/artifacts.py`.

Environment overrides:

- `LATINX_HF_REPO_ID`: alternate Hugging Face repo id.
- `LATINX_HF_REVISION`: branch, tag, or commit revision.
- `LATINX_HF_CACHE_DIR`: custom Hugging Face cache directory.

Expected public files:

- `g2p.pt`
- `ar_decoder.pt`
- `hifi.pt`
- `vq_autoencoder.pt`
- `config.json`

The phoneme tokenizer and G2P tokenizer dictionaries are small and kept in git.
`config.json` is intentionally checked on the Hub by the artifact downloader so
Hugging Face model-download analytics include this repository in normal setup
flows.

## Artifact checks

Validate the Hugging Face file layout without downloading the large weights:

```bash
python scripts/download_artifacts.py --check-only
```

Download all runtime artifacts into the Hugging Face cache:

```bash
python scripts/download_artifacts.py
```

## Runtime compatibility notes

Observed Python compatibility: 3.10, 3.11, 3.12, and 3.13.

Observed environment evidence:

| Environment | Status | Notes |
|---|---|---|
| Linux CPU, Python 3.13, current repo requirements | OK | Validated by maintainer smoke tests and minimal PT-BR inference. |
| Windows CPU, Python 3.10–3.13 range observed | OK | Clean notebook test reached inference and exposed only the audio-saving dependency issue below. |
| Windows NVIDIA GPU | OK with manual Torch/CUDA install | Install `torch`, `torchaudio`, and `torchvision` from the official PyTorch selector for the local driver/CUDA combination before installing the remaining requirements. |
| Windows audio saving with TorchCodec/Torchaudio | Requires FFmpeg full/shared | Static/`essentials` FFmpeg builds may fail with `torchcodec_core*.dll` load errors. |

These are observed validation points, not a guarantee for every CUDA driver, GPU, or package-manager combination.

## Windows FFmpeg/TorchCodec troubleshooting

If Windows inference reaches the audio-saving stage and fails with an error like:

```text
OSError: Could not load ... torchcodec_core4.dll
```

install the FFmpeg **Release Full Shared** build, such as `ffmpeg-release-full-shared.7z` from Gyan.dev, and point `FFMPEG_SHARED_PATH` to the extracted `bin` directory or installation root:

```bat
set FFMPEG_SHARED_PATH=C:\ffmpeg_shared\bin
python scripts\run_inference.py --text "Olá, este é um teste curto." --lang pt --output-dir inference_outputs
```

For Git Bash on Windows, use an exported and quoted value such as:

```bash
export FFMPEG_SHARED_PATH='C:/ffmpeg_shared/bin'
# or
export FFMPEG_SHARED_PATH='/c/ffmpeg_shared/bin'
```

The runtime calls `setup_windows_ffmpeg_dlls()` before importing TorchCodec/Torchaudio-sensitive modules. It checks `FFMPEG_SHARED_PATH`, `C:\ffmpeg_shared\bin`, `C:\ffmpeg\bin`, `%USERPROFILE%\ffmpeg_shared\bin`, and `%USERPROFILE%\ffmpeg\bin`, but it only accepts candidates containing FFmpeg shared DLLs (`avcodec*.dll`, `avformat*.dll`, and `avutil*.dll`). This prevents an installed static/`essentials` FFmpeg directory from winning over a valid shared build.

## Smoke tests

Verify imports only:

```bash
python scripts/smoke_test.py --imports-only
```

Load the full model stack. This may download artifacts if they are not cached yet:

```bash
python scripts/smoke_test.py --load-models
```

Choose a device explicitly when needed:

```bash
python scripts/smoke_test.py --load-models --device cuda
python scripts/smoke_test.py --load-models --device cpu
```

## Inference validation examples

Minimal PT-BR generation:

```bash
python scripts/run_inference.py \
  --text "Olá, este é um teste curto de síntese de fala." \
  --lang pt \
  --output-dir inference_outputs \
  --seed 123
```

Short multilingual/batched generation:

```bash
python scripts/run_inference.py \
  --text "Olá." --lang pt \
  --text "Hello." --lang en \
  --output-dir inference_outputs_multilingual \
  --seed 123
```

Conditional-audio generation:

```bash
python scripts/run_inference.py \
  --text "Teste com voz de referência." \
  --lang pt \
  --cond-audio-path /path/to/reference_audio.wav \
  --output-dir inference_outputs_conditional \
  --seed 456
```

## Numeric text normalization check

The inference pipeline should expand numeric values before G2P. A lightweight check is:

```bash
python - <<'PY'
from models.latinx.inference_utils import prepare_texts

class FakeG2P:
    def predict_batch_of_texts(self, texts, langs):
        print(texts[0])
        return [texts[0]]

class FakeTokenizer:
    def tokenize(self, text):
        return [1, 2, 3]

prepare_texts(["Tenho 2 testes e 87%."], ["pt"], FakeG2P(), FakeTokenizer())
PY
```

Expected output includes:

```text
Tenho dois testes e oitenta e sete por cento.
```

## Release checklist

Before merging or tagging a release, run at least:

```bash
python -m py_compile $(git ls-files '*.py')
python scripts/download_artifacts.py --check-only
python scripts/smoke_test.py --imports-only
python scripts/smoke_test.py --load-models
python scripts/run_inference.py --text "Olá, este é um teste curto." --lang pt --output-dir inference_outputs
```

Recommended additional checks:

```bash
python scripts/run_inference.py \
  --text "Olá." --lang pt \
  --text "Hello." --lang en \
  --output-dir inference_outputs_multilingual \
  --seed 123

python scripts/run_inference.py \
  --text "Teste com voz de referência." \
  --lang pt \
  --cond-audio-path /path/to/reference_audio.wav \
  --output-dir inference_outputs_conditional \
  --seed 456
```

## Most recent local validation evidence

During pre-release cleanup, the CPU environment at `/tmp/latinx-inference-venv` validated:

- import-only smoke test;
- full model-stack loading;
- minimal PT-BR CPU inference;
- short multilingual PT/EN batched inference;
- conditional-audio inference using a generated reference WAV;
- syntax check with `python -m py_compile $(git ls-files '*.py')`.

The temporary validation environment is not part of the repository and should not be referenced as a required user path.
