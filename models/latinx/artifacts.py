"""Artifact locations and Hugging Face Hub download helpers for LatinX.

The public model artifacts live in the Hugging Face Hub repository
``LuisChary/LatinX-TTS`` as flat files.  The runtime loaders should ask this
module for checkpoint paths instead of hard-coding local training paths.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]

HF_REPO_ID = os.environ.get("LATINX_HF_REPO_ID", "LuisChary/LatinX-TTS")
HF_REPO_TYPE = "model"
HF_REVISION = os.environ.get("LATINX_HF_REVISION")
HF_CACHE_DIR = os.environ.get("LATINX_HF_CACHE_DIR")


@dataclass(frozen=True)
class Artifact:
    """Metadata for one downloadable runtime artifact."""

    name: str
    filename: str
    description: str
    legacy_path: Path


ARTIFACTS: dict[str, Artifact] = {
    "g2p": Artifact(
        name="g2p",
        filename="g2p.pt",
        description="Grapheme-to-phoneme checkpoint",
        legacy_path=REPO_ROOT
        / "modelos_treinados/g2p/v2_small_balanced/models_95001.pt",
    ),
    "ar_decoder": Artifact(
        name="ar_decoder",
        filename="ar_decoder.pt",
        description="Autoregressive Transformer decoder checkpoint",
        legacy_path=REPO_ROOT
        / "modelos_treinados/auto-regressive/preference/400k_basev5_hb/models_3601.pt",
    ),
    "hifi": Artifact(
        name="hifi",
        filename="hifi.pt",
        description="HiFi-GAN vocoder checkpoint",
        legacy_path=REPO_ROOT / "modelos_treinados/hifi/hifi_novo_big_v2/last.pt",
    ),
    "vq_autoencoder": Artifact(
        name="vq_autoencoder",
        filename="vq_autoencoder.pt",
        description="VQ autoencoder checkpoint",
        legacy_path=REPO_ROOT
        / "modelos_treinados/vq_autoencoder/vq_autoencoder_v43/last.pt",
    ),
    "config": Artifact(
        name="config",
        filename="config.json",
        description="Hugging Face model metadata/configuration file",
        legacy_path=REPO_ROOT / "config.json",
    ),
}

# Small tokenizer tables used by the runtime. These are kept in git for now.
PHONEME_TOKENIZER = REPO_ROOT / "src/PhonTokenizer/tokenizer_v3.json"
G2P_TOKENIZE = REPO_ROOT / "models/g2p/dicts/tokenize_3.json"
G2P_UNTOKENIZE = REPO_ROOT / "models/g2p/dicts/untokenize_3.json"

# Backwards-compatible names for callers that still import constants directly.
G2P_CHECKPOINT = ARTIFACTS["g2p"].legacy_path
AR_DECODER_CHECKPOINT = ARTIFACTS["ar_decoder"].legacy_path
HIFI_CHECKPOINT = ARTIFACTS["hifi"].legacy_path
VQ_AUTOENCODER_CHECKPOINT = ARTIFACTS["vq_autoencoder"].legacy_path


def iter_artifacts() -> Iterable[Artifact]:
    """Return the runtime artifacts in a stable display/download order."""

    return ARTIFACTS.values()


def get_artifact(name: str) -> Artifact:
    """Return artifact metadata or raise a clear error for unknown names."""

    try:
        return ARTIFACTS[name]
    except KeyError as exc:
        valid = ", ".join(sorted(ARTIFACTS))
        raise KeyError(
            f"Unknown LatinX artifact {name!r}. Valid names: {valid}"
        ) from exc


def hf_hub_download_kwargs() -> dict[str, str]:
    """Common Hugging Face Hub download kwargs, excluding repo_id/filename."""

    kwargs: dict[str, str] = {"repo_type": HF_REPO_TYPE}
    if HF_REVISION:
        kwargs["revision"] = HF_REVISION
    if HF_CACHE_DIR:
        kwargs["cache_dir"] = HF_CACHE_DIR
    return kwargs


def download_artifact(name: str, force_download: bool = False) -> Path:
    """Download one artifact from the Hugging Face Hub and return its local path.

    Files are cached by ``huggingface_hub``. Set ``LATINX_HF_CACHE_DIR`` to choose
    a cache directory, ``LATINX_HF_REPO_ID`` to override the repository, or
    ``LATINX_HF_REVISION`` to pin a revision.
    """

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - exercised only without deps
        raise RuntimeError(
            "huggingface_hub is required to download LatinX artifacts. "
            "Install it or use the project's requirements.txt."
        ) from exc

    artifact = get_artifact(name)
    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=artifact.filename,
        force_download=force_download,
        **hf_hub_download_kwargs(),
    )
    return Path(path)


def resolve_artifact_path(name: str, download: bool = True) -> Path:
    """Resolve the checkpoint path for a runtime artifact.

    If the previous local training-tree path exists, it is used first. Otherwise,
    when ``download`` is true, the flat file is downloaded from the Hugging Face
    Hub and the cache path is returned.
    """

    artifact = get_artifact(name)
    if artifact.legacy_path.exists():
        return artifact.legacy_path
    if download:
        return download_artifact(name)
    return artifact.legacy_path


def download_all_artifacts(force_download: bool = False) -> dict[str, Path]:
    """Download every large runtime artifact and return name -> local path."""

    return {
        artifact.name: download_artifact(artifact.name, force_download=force_download)
        for artifact in iter_artifacts()
    }
