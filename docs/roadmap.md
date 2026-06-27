# LatinX inference roadmap

This is the working checklist for the `inference` branch. It records known follow-ups before the repository is ready for public/research use.

## P0 — Required before a usable public inference release

- [x] Finalize `requirements.txt`.
  - Luis validated the working inference stack locally on branch `requirements_valido`.
  - The current pre-release branch keeps the validated runtime pins and isolates optional Flash Attention installation from the base requirements.
- [x] Upload the large model artifacts to Hugging Face Hub.
  - Repo: `LuisChary/LatinX-TTS`.
  - Flat artifact names confirmed by Luis:
    - `g2p.pt`
    - `ar_decoder.pt`
    - `hifi.pt`
    - `vq_autoencoder.pt`
    - `config.json`
- [x] Implement artifact download from Hugging Face Hub.
  - `models/latinx/artifacts.py` centralizes the repo id, filenames, env overrides, and `huggingface_hub.hf_hub_download` calls.
  - `scripts/download_artifacts.py --check-only` validates the flat Hub layout without downloading large weights, including `config.json` for Hugging Face download tracking.
  - Runtime loaders now download/cache missing artifacts automatically and load direct state dicts.
- [x] Verify the end-to-end inference path locally after dependencies and artifacts are available.
  - Luis validated the minimal PT-BR inference path locally.
  - Multilingual/batched inference was tested after adding seeded generation and quieting optional debug output.
  - Conditional-audio inference was tested with a generated reference WAV.

## P1 — Repository quality and release readiness

- [x] Remove commented-out historical code paths.
  - Final audit pass removed stale debug comments, local demo blocks, and historical absolute-path examples while keeping comments that explain current inference behavior or checkpoint compatibility.
- [ ] Prune unused PyTorch module declarations from the inference surface.
  - The vendored `src/charylumodels` tree and model declaration files may contain classes/functions copied from the broader training library but not needed by LatinX inference.
  - Do this conservatively: first build an import/reference map from the `LatinX` runtime entry point, then remove only definitions that are neither imported nor required by checkpoint `state_dict` module names.
  - Preserve classes that are needed only for `torch.load`/`load_state_dict`, nested module construction, config compatibility, or public examples even if simple text search marks them as unused.
  - First low-risk pass completed for HiFi-GAN: removed training-only discriminator modules/losses and training config constants, keeping the inference `Generator` stack and its config.
  - Second low-risk pass completed for VQ autoencoder: kept the `model_5_params` inference config and removed training-only discriminator/lambda code.
  - Third low-risk pass completed for VQ codebooks: kept only the `ProjectionCodebook` used by `VQAutoEncoder` and removed unused experimental codebook variants.
  - Fourth pass completed for the AR decoder: kept only the `ConditinedFlattenARCodecDecoder` runtime wrapper and the `FalttenMelDecoderV2` inference architecture required by the public checkpoint.
- [x] Add a README tutorial.
  - Installation assumptions.
  - Automatic artifact resolution note.
  - Minimal CLI example.
  - Conditional audio example.
  - Output tensor/audio format expectations.
- [x] Add license terms for research/non-commercial use.
  - The repository is licensed under CC BY-NC 4.0 to match the model weights.
  - The README includes an ethical-use disclaimer for reference-audio conditioning and voice cloning.
- [x] Add paper citation.
  - Uses the current public arXiv version: https://arxiv.org/abs/2509.05863.
  - BRACIS is intentionally not mentioned until the public venue version is available.
- [x] Add Hugging Face model-card draft.
  - `docs/model-card.md` is ready to adapt/copy into the model repository README.
- [x] Audit remaining absolute paths and historical checkpoint references.
  - Runtime paths are centralized in `models/latinx/artifacts.py`.
  - Legacy checkpoint paths are kept only as explicit fallback metadata in `models/latinx/artifacts.py` and `docs/artifact-map.md`.

## P2 — Polish / after the first usable release

- [ ] Implement CLI usage.
  - Do this after API, requirements, and artifact download are stable.
  - Possible shape:
    - `latinx-inference generate --text "..." --lang pt --cond-audio path.wav --out out.wav`
    - `latinx-inference download-artifacts --repo-id luischary/...`
- [ ] General code polish / best practices.
  - Normalize naming and typos where safe, for example `ConditinedFlattenARCodecDecoder` if changing it will not break checkpoints or imports.
  - Reduce duplicated imports such as repeated `Generator` import in `models/latinx/inference.py`.
  - Add type hints to the public API surface.
  - Make device handling more consistent, especially CPU vs CUDA and `torch.autocast(device_type="cuda")` in generation utilities.
- [ ] Consider adding smoke tests that do not require full model weights.
  - Import-only tests for lightweight modules.
  - Path constant tests for `models/latinx/artifacts.py`.
  - Text normalization tests for `src/num_to_text`.
- [ ] Consider optional packaging.
  - `pyproject.toml` only after the import/package layout is stable.
  - Expose the CLI through a console script if/when packaging is added.

## Notes from the cleanup pass

- `src/num_to_text` is not dead code. It is part of inference text normalization and is now called before G2P in `models/latinx/inference_utils.py`.
- The repo intentionally keeps these small tokenizer assets in git for now:
  - `src/PhonTokenizer/tokenizer_v3.json`
  - `models/g2p/dicts/tokenize_3.json`
  - `models/g2p/dicts/untokenize_3.json`
- Large checkpoints should not be committed to git. Keep them in Hugging Face Hub and download into the paths defined in `models/latinx/artifacts.py`.
- Full dependencies and CPU validation are available in the temporary venv `/tmp/latinx-inference-venv` during this cleanup session. The pruned stack passed import-only, model-loading, minimal PT-BR CPU inference, short PT/EN batched inference, and conditional-audio inference using a generated reference WAV.
