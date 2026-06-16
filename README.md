# latinx-inference

Public inference code for LatinX, a multilingual voice-preserving TTS component for cascaded speech-to-speech translation.

This branch contains the pre-release inference path:

- inference-facing model code only;
- local vendored `src/charylumodels` code instead of the external `charylu-models` package;
- centralized Hugging Face artifact metadata and download/cache logic in `models/latinx/artifacts.py`;
- public Hub checkpoints loaded from `LuisChary/LatinX-TTS` using the flat filenames `g2p.pt`, `ar_decoder.pt`, `hifi.pt`, and `vq_autoencoder.pt`.

## Install

Create and activate a clean virtual environment, then install the validated runtime requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Flash Attention is optional. If your CUDA/PyTorch environment supports it, install it after the base requirements:

```bash
pip install flash-attn==2.8.3.post1 --no-build-isolation
```

`psutil` and `ninja` are already listed in `requirements.txt` because they are useful for the optional Flash Attention build path.

## Artifacts

The default model repository is `LuisChary/LatinX-TTS`. You can override it with environment variables:

- `LATINX_HF_REPO_ID`: alternate Hugging Face repo id;
- `LATINX_HF_REVISION`: branch/tag/commit revision;
- `LATINX_HF_CACHE_DIR`: custom Hugging Face cache directory.

Check that the expected files exist in the Hub repo without downloading weights:

```bash
python scripts/download_artifacts.py --check-only
```

Download all runtime artifacts into the Hugging Face cache:

```bash
python scripts/download_artifacts.py
```

The runtime loaders call `resolve_artifact_path(...)`, so they use the old local training-tree path when it exists and otherwise download/cache the public flat files from the Hub.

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

## Run inference

Minimal PT-BR example:

```bash
python scripts/run_inference.py \
  --text "Olá, isso é um teste do LatinX." \
  --lang pt \
  --output-dir inference_outputs
```

Multiple languages. By default, the script generates each item sequentially. This is slower than a single batch, but it is safer for pre-release validation because it avoids batch-cache/finalization interactions during stochastic decoding:

```bash
python scripts/run_inference.py \
  --text "Eu estou com a doença da vaca louca" --lang pt \
  --text "I think I have mad cow disease" --lang en \
  --text "yo creo que tengo la enfermedad de la vaca loca" --lang es \
  --text "Je suis atteint de la maladie de la vache folle" --lang fr \
  --output-dir inference_outputs \
  --seed 1234
```

To intentionally exercise batched generation, add `--batch`:

```bash
python scripts/run_inference.py \
  --text "Eu estou com a doença da vaca louca" --lang pt \
  --text "I think I have mad cow disease" --lang en \
  --batch \
  --output-dir inference_outputs_batch
```

With conditioning/reference audio:

```bash
python scripts/run_inference.py \
  --text "Olá, isso é um teste do LatinX." \
  --lang pt \
  --cond-audio-path /path/to/reference_audio.wav \
  --output-dir inference_outputs
```

Generated files are written as `output_0.wav`, `output_1.wav`, etc. inside the output directory.

## Release checklist

Before merging this branch into `main`, run at least:

```bash
python -m py_compile $(git ls-files '*.py')
python scripts/download_artifacts.py --check-only
python scripts/smoke_test.py --imports-only
python scripts/smoke_test.py --load-models
python scripts/run_inference.py --text "Olá, isso é um teste." --lang pt --output-dir inference_outputs
```

## More details

- `docs/artifact-map.md`: runtime code map and exact checkpoint/tokenizer files expected by the code.
- `docs/roadmap.md`: remaining work before a broader public/research release.
