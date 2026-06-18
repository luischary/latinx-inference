#!/usr/bin/env python3
"""Run a small LatinX inference example."""

from __future__ import annotations

import argparse
import random
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.latinx.platform_utils import (  # noqa: E402
    setup_windows_ffmpeg_dlls,
    windows_audio_dependency_hint,
)

setup_windows_ffmpeg_dlls()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        action="append",
        dest="texts",
        help="Text to synthesize. Can be passed multiple times. Defaults to one PT-BR sentence.",
    )
    parser.add_argument(
        "--lang",
        action="append",
        dest="langs",
        help="Language code for each --text. Can be passed multiple times. Defaults to pt.",
    )
    parser.add_argument(
        "--cond-audio-path",
        help="Optional conditioning/reference audio path for voice preservation.",
    )
    parser.add_argument(
        "--output-dir",
        default="inference_outputs",
        help="Directory where generated wav files are written.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device. Default: auto.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Optional random seed for reproducible sampling.",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested

    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int | None) -> None:
    if seed is None:
        return

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_warnings() -> None:
    # HiFi-GAN currently uses torch.nn.utils.weight_norm. PyTorch emits a
    # deprecation warning for this API, but it is expected for this checkpointed
    # architecture and does not affect inference.
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message=r".*torch\.nn\.utils\.weight_norm.*deprecated.*",
    )


def main() -> None:
    configure_warnings()
    args = parse_args()
    texts = args.texts or ["Olá, isso é um teste do LatinX."]
    langs = args.langs or ["pt"]
    if len(texts) != len(langs):
        raise SystemExit(
            f"Expected the same number of --text and --lang values, got {len(texts)} and {len(langs)}."
        )

    import torchaudio
    from models.latinx.inference import LatinX

    device = resolve_device(args.device)
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = LatinX(device=device)
    audios = model.generate(texts, langs, cond_audio_path=args.cond_audio_path)

    for index, audio in enumerate(audios):
        output_path = output_dir / f"output_{index}.wav"
        try:
            torchaudio.save(str(output_path), audio, 16000)
        except Exception as exc:
            hint = windows_audio_dependency_hint(exc)
            if hint is not None:
                raise RuntimeError(hint) from exc
            raise
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
