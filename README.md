# latinx-inference

Public inference code for LatinX, a multilingual voice-preserving TTS component for cascaded speech-to-speech translation.

This branch is being cleaned as the inference branch. The current focus is:

- keep only the inference-facing code path;
- preserve `src/num_to_text` as part of text normalization before G2P;
- centralize Hugging Face artifact metadata and download/cache logic in `models/latinx/artifacts.py`;
- load public Hub checkpoints from `LuisChary/LatinX-TTS` using the flat filenames `g2p.pt`, `ar_decoder.pt`, `hifi.pt`, and `vq_autoencoder.pt`.

See:

- `docs/artifact-map.md` for the runtime code map and the exact checkpoint/tokenizer files expected by the code.
- `docs/roadmap.md` for the remaining work before a usable public/research release.
