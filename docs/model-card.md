---
license: cc-by-nc-4.0
language:
- pt
- en
- es
- fr
- it
- ro
tags:
- text-to-speech
- speech-synthesis
- multilingual
- voice-preservation
- speech-to-speech-translation
- pytorch
pipeline_tag: text-to-speech
library_name: pytorch
---

# LatinX TTS

LatinX is a multilingual, voice-preserving text-to-speech model component designed for cascaded speech-to-speech translation research. It generates 16 kHz speech from text and a language code, with optional reference audio conditioning to preserve voice characteristics.

This model card describes the public checkpoint repository used by the inference code in `latinx-inference`.

## Model details

- Model name: LatinX TTS
- Paper: [LatinX: Aligning a Multilingual TTS Model with Direct Preference Optimization](https://arxiv.org/abs/2509.05863)
- Authors: Luis Felipe Chary and Miguel Arjona Ramirez
- License: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)
- Supported language codes: `pt`, `en`, `es`, `fr`, `it`, `ro`
- Output format: 16 kHz waveform

## Intended use

LatinX is intended for non-commercial research and academic use, including:

- multilingual text-to-speech experiments;
- cascaded speech-to-speech translation research;
- voice-preserving synthesis studies with consenting reference speakers;
- reproducibility and evaluation of the associated paper.

## Out-of-scope use

Do not use LatinX for:

- impersonation or deceptive voice cloning;
- generating speech in another person's voice without consent;
- fraud, harassment, misinformation, or social engineering;
- commercial products or services;
- any use that violates applicable laws, privacy rights, publicity rights, or ethical guidelines.

## Architecture overview

The public inference stack includes:

1. Text normalization, including numeric value expansion via bundled `num_to_text` rules.
2. Grapheme-to-phoneme conversion.
3. Phoneme tokenization.
4. Autoregressive acoustic-token generation.
5. VQ acoustic autoencoder decoding.
6. HiFi-GAN waveform synthesis.

The inference repository automatically resolves the following checkpoint files from the Hugging Face model repository:

- `g2p.pt`
- `ar_decoder.pt`
- `hifi.pt`
- `vq_autoencoder.pt`

Small tokenizer assets are kept in the inference repository.

## How to use

Clone the inference repository and install its requirements:

```bash
git clone https://github.com/luischary/latinx-inference.git
cd latinx-inference
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run a minimal generation example:

```bash
python scripts/run_inference.py \
  --text "Olá, isso é um teste do LatinX." \
  --lang pt \
  --output-dir inference_outputs
```

Run with reference audio conditioning:

```bash
python scripts/run_inference.py \
  --text "Olá, isso é um teste do LatinX." \
  --lang pt \
  --cond-audio-path /path/to/reference_audio.wav \
  --output-dir inference_outputs
```

## Training and alignment

LatinX is described in the associated arXiv paper:

[LatinX: Aligning a Multilingual TTS Model with Direct Preference Optimization](https://arxiv.org/abs/2509.05863)

For full training and alignment details, refer to the paper. This public repository focuses on the inference path and does not include the original training pipeline.

## Limitations

- Voice preservation depends on the quality, duration, and suitability of the reference audio.
- Pronunciation and prosody quality may vary across languages, speakers, domains, and text styles.
- Numeric normalization is applied before G2P, but unusual formats, abbreviations, names, acronyms, or mixed-language text may still be mispronounced.
- The model is released for research and non-commercial use only.
- The inference code is intended for reproducibility and experimentation, not for production voice-cloning services.

## Ethical considerations

Because LatinX can synthesize speech with reference-audio conditioning, users must obtain appropriate consent before using a person's voice. Generated speech should be clearly disclosed as synthetic when there is any possibility of confusion. The model must not be used for impersonation, deception, fraud, harassment, misinformation, or other harmful voice-cloning scenarios.

## Citation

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
