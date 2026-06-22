# LatinX inference artifact map

This branch keeps the repository focused on inference code. Large model checkpoints live outside git in the Hugging Face Hub model repository `LuisChary/LatinX-TTS`. Runtime loaders resolve/download those files through `models/latinx/artifacts.py` before running inference.

## Runtime entry points

- `models/latinx/inference.py`
  - Public `LatinX` class.
  - Loads G2P, autoregressive mel-token decoder, VQ autoencoder, HiFi generator, and phoneme tokenizer.
- `models/latinx/inference_utils.py`
  - Text preprocessing, G2P preparation, conditioning audio encoding, generation loop, and final audio reconstruction.
  - Uses `src.num_to_text.conversor.converte_numeros_texto` before G2P, so `src/num_to_text` is part of inference and must remain.
- `scripts/download_artifacts.py`
  - Checks/downloads the expected Hugging Face artifacts.
- `scripts/smoke_test.py`
  - Import and model-loading smoke tests.
- `scripts/run_inference.py`
  - Small CLI example for generating audio.

## Hugging Face Hub artifacts

The default Hub repo is `LuisChary/LatinX-TTS`. It uses a flat layout:

| Component | HF filename | Previous local training-tree path accepted as fallback |
| --- | --- | --- |
| G2P checkpoint | `g2p.pt` | `modelos_treinados/g2p/v2_small_balanced/models_95001.pt` |
| AR decoder checkpoint | `ar_decoder.pt` | `modelos_treinados/auto-regressive/preference/400k_basev5_hb/models_3601.pt` |
| HiFi checkpoint | `hifi.pt` | `modelos_treinados/hifi/hifi_novo_big_v2/last.pt` |
| VQ autoencoder checkpoint | `vq_autoencoder.pt` | `modelos_treinados/vq_autoencoder/vq_autoencoder_v43/last.pt` |
| Phoneme tokenizer | kept in git | `src/PhonTokenizer/tokenizer_v3.json` |
| G2P tokenizer table | kept in git | `models/g2p/dicts/tokenize_3.json` |
| G2P inverse tokenizer table | kept in git | `models/g2p/dicts/untokenize_3.json` |

The public HF checkpoints are expected to be direct `state_dict`s. The loaders keep a compatibility fallback for the previous nested checkpoint keys (`modelo`, `model`, `generator`, `autoencoder`) so old local artifacts can still be used while migrating.

### Download/check commands

Validate the Hub file layout without downloading the large weights:

```bash
python scripts/download_artifacts.py --check-only
```

Download everything into the Hugging Face cache:

```bash
python scripts/download_artifacts.py
```

Environment overrides:

- `LATINX_HF_REPO_ID` — alternate Hub repo id.
- `LATINX_HF_REVISION` — pin a branch/tag/commit.
- `LATINX_HF_CACHE_DIR` — choose a dedicated HF cache directory.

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

## Remaining release cleanup

- Keep README commands in sync with the validated install/runtime flow.
- Replace or document any remaining historical absolute paths outside the active runtime path.
- Add more automated tests when a lightweight fixture or mock artifact flow is available.
- See `docs/validation.md` for smoke tests, release checks, and recent validation evidence.
