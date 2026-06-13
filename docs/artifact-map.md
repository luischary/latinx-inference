# LatinX inference artifact map

This branch keeps the repository focused on inference code. Large model checkpoints should live outside git, preferably in a Hugging Face Hub model repository, and be downloaded into the paths below before running inference.

## Runtime entry points

- `models/latinx/inference.py`
  - Public `LatinX` class.
  - Loads G2P, autoregressive mel-token decoder, VQ autoencoder, HiFi generator, and phoneme tokenizer.
- `models/latinx/inference_utils.py`
  - Text preprocessing, G2P preparation, conditioning audio encoding, generation loop, and final audio reconstruction.
  - Uses `src.num_to_text.conversor.converte_numeros_texto` before G2P, so `src/num_to_text` is part of inference and must remain.
- `teste_nova_inferencia.py`
  - Minimal local smoke/example script.

## Artifact path constants

Centralized in `models/latinx/artifacts.py`.

| Component | Local path expected by code | Source / upload target |
| --- | --- | --- |
| G2P checkpoint | `modelos_treinados/g2p/v2_small_balanced/models_95001.pt` | Hugging Face Hub |
| AR decoder checkpoint | `modelos_treinados/auto-regressive/preference/400k_basev5_hb/models_3601.pt` | Hugging Face Hub |
| HiFi checkpoint | `modelos_treinados/hifi/hifi_novo_big_v2/last.pt` | Hugging Face Hub |
| VQ autoencoder checkpoint | `modelos_treinados/vq_autoencoder/vq_autoencoder_v43/last.pt` | Hugging Face Hub |
| Phoneme tokenizer | `src/PhonTokenizer/tokenizer_v3.json` | Kept in git for now |
| G2P tokenizer table | `models/g2p/dicts/tokenize_3.json` | Kept in git for now |
| G2P inverse tokenizer table | `models/g2p/dicts/untokenize_3.json` | Kept in git for now |

Suggested Hugging Face Hub layout: mirror the local `modelos_treinados/...` tree exactly, so a downloader can materialize files without path translation.

```text
modelos_treinados/
  g2p/
    v2_small_balanced/
      models_95001.pt
  auto-regressive/
    preference/
      400k_basev5_hb/
        models_3601.pt
  hifi/
    hifi_novo_big_v2/
      last.pt
  vq_autoencoder/
    vq_autoencoder_v43/
      last.pt
```

## Runtime code map

### Text and phoneme preparation

- `src/num_to_text/conversor.py`
- `src/num_to_text/regras/*.py`
- `src/PhonTokenizer/tokenizer.py`
- `src/PhonTokenizer/tokenizer_v3.json`
- `models/g2p/model.py`
- `models/g2p/predictor.py`
- `models/g2p/dicts/tokenize_3.json`
- `models/g2p/dicts/untokenize_3.json`
- `src/g2p_models/models/base_encoder/model.py`
- `src/g2p_models/models/base_decoder/model.py`
- `src/g2p_models/transformer/*.py` except removed training/generation helpers

### Audio token generation

- `models/armodel/inference.py`
- `models/armodel/model.py`
- `src/charylumodels/transformer/*.py` except removed training/generation helpers
- `src/decoding.py`

### Audio reconstruction

- `models/vqautoencoder/model_2.py`
- `models/vqautoencoder/codebook.py`
- `models/vqautoencoder/configs.py`
- `models/image/common_2.py`
- `models/hifi/model.py`
- `models/hifi/configs.py`
- `src/audio_utils.py`

## Removed from this branch

Removed files were training notebooks/scripts, unused model variants, raw dictionary sources/duplicates, and local recording/export experiments. The cleanup intentionally preserved:

- `src/num_to_text/**`
- `src/PhonTokenizer/tokenizer_v3.json`
- `models/g2p/dicts/tokenize_3.json`
- `models/g2p/dicts/untokenize_3.json`
- Runtime architecture modules needed by the inference loaders.

## Open TODOs

- Add an actual Hugging Face Hub downloader once the final repo id and artifact naming are decided.
- Finalize `requirements.txt`; the current file still reflects the source environment and is likely broader than the cleaned inference surface.
- Replace remaining commented historical absolute paths with notes or config once final checkpoint names are confirmed.
