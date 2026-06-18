#!/usr/bin/env python3
"""Small smoke tests for the LatinX inference package.

Use this before running a full generation job:

    python scripts/smoke_test.py --imports-only
    python scripts/smoke_test.py --load-models
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.latinx.platform_utils import setup_windows_ffmpeg_dlls  # noqa: E402

setup_windows_ffmpeg_dlls()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--imports-only",
        action="store_true",
        help="Only import the main runtime modules, without loading checkpoints.",
    )
    parser.add_argument(
        "--load-models",
        action="store_true",
        help="Instantiate LatinX and load all checkpoints. This may download artifacts.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device used with --load-models. Default: auto.",
    )
    return parser.parse_args()


def import_runtime_modules() -> None:
    from models.armodel.inference import ConditinedFlattenARCodecDecoder  # noqa: F401
    from models.g2p.predictor import Charylu_G2P  # noqa: F401
    from models.latinx.inference import LatinX  # noqa: F401

    print("OK: runtime imports succeeded")


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested

    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_models(device: str) -> None:
    from models.latinx.inference import LatinX

    resolved_device = resolve_device(device)
    print(f"Loading LatinX on {resolved_device}...")
    LatinX(device=resolved_device)
    print("OK: LatinX model stack loaded")


def main() -> None:
    args = parse_args()
    if not args.imports_only and not args.load_models:
        args.imports_only = True

    if args.imports_only:
        import_runtime_modules()
    if args.load_models:
        load_models(args.device)


if __name__ == "__main__":
    main()
