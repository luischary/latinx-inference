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

Create and activate a clean virtual environment, then install the runtime requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Flash Attention is optional. If your CUDA/PyTorch environment supports it, install it after the base requirements:

```bash
pip install flash-attn==2.8.3.post1 --no-build-isolation
```

## Run inference

The runtime automatically resolves the public checkpoints from the Hugging Face model repository `LuisChary/LatinX-TTS` when they are not already cached.

Minimal example:

```bash
python scripts/run_inference.py \
  --text "Olá, isso é um teste do LatinX." \
  --lang pt \
  --output-dir inference_outputs
```

Multiple languages:

```bash
python scripts/run_inference.py \
  --text "Eu estou com a doença da vaca louca" --lang pt \
  --text "I think I have mad cow disease" --lang en \
  --text "yo creo que tengo la enfermedad de la vaca loca" --lang es \
  --text "Je suis atteint de la maladie de la vache folle" --lang fr \
  --text "Penso di avere il morbo della mucca pazza" --lang it \
  --text "Cred că am boala vacii nebune" --lang ro \
  --output-dir inference_outputs \
  --seed 1234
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
