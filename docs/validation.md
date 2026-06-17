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

The phoneme tokenizer and G2P tokenizer dictionaries are small and kept in git.

## Artifact checks

Validate the Hugging Face file layout without downloading the large weights:

```bash
python scripts/download_artifacts.py --check-only
```

Download all runtime artifacts into the Hugging Face cache:

```bash
python scripts/download_artifacts.py
```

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
  --text "Olá, isso é um teste." \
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
python scripts/run_inference.py --text "Olá, isso é um teste." --lang pt --output-dir inference_outputs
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
