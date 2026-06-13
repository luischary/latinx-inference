# LatinX inference roadmap

This is the working checklist for the `inference` branch. It records known follow-ups before the repository is ready for public/research use.

## P0 — Required before a usable public inference release

- [ ] Finalize `requirements.txt`.
  - Luis will test version combinations locally, especially PyTorch/Torchaudio/CUDA compatibility.
  - After the working stack is known, reduce requirements to the minimum inference surface rather than the original training environment.
- [ ] Upload the large model artifacts to Hugging Face Hub.
  - Suggested layout is documented in `docs/artifact-map.md`.
  - Required checkpoints:
    - `modelos_treinados/g2p/v2_small_balanced/models_95001.pt`
    - `modelos_treinados/auto-regressive/preference/400k_basev5_hb/models_3601.pt`
    - `modelos_treinados/hifi/hifi_novo_big_v2/last.pt`
    - `modelos_treinados/vq_autoencoder/vq_autoencoder_v43/last.pt`
- [ ] Implement artifact download from Hugging Face Hub.
  - Add a small, explicit downloader script or function.
  - It should materialize the exact local paths expected by `models/latinx/artifacts.py`.
  - Prefer idempotent behavior: skip existing files unless `--force` is passed.
- [ ] Verify the end-to-end inference path locally after dependencies and artifacts are available.
  - Instantiate `LatinX`.
  - Test at least one short text per supported language if possible: `pt`, `en`, `es`, `it`, `fr`, `ro`.
  - Test one conditional-audio generation path.

## P1 — Repository quality and release readiness

- [ ] Remove commented-out historical code paths.
  - Priority files spotted during cleanup:
    - `models/latinx/inference.py`
    - `models/armodel/inference.py`
    - `models/hifi/configs.py`
    - `models/vqautoencoder/configs.py`
  - Keep only comments that explain current behavior or important model choices.
- [ ] Add a README tutorial.
  - Installation assumptions.
  - Artifact download step.
  - Minimal Python API example.
  - Conditional audio example.
  - Output tensor/audio format expectations.
- [ ] Add license terms for research-only use.
  - Decide whether to use an existing license with an additional research-only notice, or a custom research license.
  - Make model artifact license and code license consistent.
- [ ] Add links to demo and paper.
  - Demo link placeholder until the public demo URL is stable.
  - Paper/arXiv link placeholder until arXiv page is live.
- [ ] Audit remaining absolute paths and historical checkpoint references.
  - Runtime paths are centralized in `models/latinx/artifacts.py`, but some commented references remain as history.
  - Replace old absolute paths with documentation notes or remove them.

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
- The current environment here does not have runtime dependencies such as NumPy/PyTorch installed, so validation so far was syntax/import-structure oriented, not real inference.
