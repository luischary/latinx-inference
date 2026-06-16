#!/usr/bin/env python3
"""Run a small LatinX inference example."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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
        "--batch",
        action="store_true",
        help=(
            "Generate all requested texts in one batch. The default is sequential "
            "generation, which is slower but safer for pre-release smoke tests."
        ),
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


def validate_audio(audio, index: int) -> None:
    import torch

    if audio.numel() == 0:
        raise RuntimeError(f"Generated audio {index} is empty.")
    if not torch.isfinite(audio).all():
        raise RuntimeError(f"Generated audio {index} contains NaN or Inf values.")
    if audio.shape[-1] == 0:
        raise RuntimeError(f"Generated audio {index} has zero samples.")


def write_outputs(audios, output_dir: Path, start_index: int = 0) -> None:
    import torchaudio

    for local_index, audio in enumerate(audios):
        index = start_index + local_index
        validate_audio(audio, index)
        output_path = output_dir / f"output_{index}.wav"
        torchaudio.save(str(output_path), audio, 16000)
        print(f"Wrote {output_path}")


def main() -> None:
    args = parse_args()
    texts = args.texts or ["Olá, isso é um teste do LatinX."]
    langs = args.langs or ["pt"]
    if len(texts) != len(langs):
        raise SystemExit(
            f"Expected the same number of --text and --lang values, got {len(texts)} and {len(langs)}."
        )

    from models.latinx.inference import LatinX

    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = LatinX(device=device)

    if args.batch:
        audios = model.generate(texts, langs, cond_audio_path=args.cond_audio_path)
        if len(audios) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} audios, got {len(audios)}.")
        write_outputs(audios, output_dir)
        return

    for index, (text, lang) in enumerate(zip(texts, langs)):
        audios = model.generate([text], [lang], cond_audio_path=args.cond_audio_path)
        if len(audios) != 1:
            raise RuntimeError(f"Expected 1 audio for item {index}, got {len(audios)}.")
        write_outputs(audios, output_dir, start_index=index)


if __name__ == "__main__":
    main()
