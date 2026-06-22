#!/usr/bin/env python3
"""Download or validate LatinX model artifacts from the Hugging Face Hub."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.latinx.artifacts import (
    HF_REPO_ID,
    download_all_artifacts,
    get_artifact,
    iter_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        choices=[artifact.name for artifact in iter_artifacts()],
        help="Download only one artifact. By default all artifacts are processed.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if the Hugging Face cache already has the file.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate that the expected flat filenames exist in the HF repo without downloading weights.",
    )
    return parser.parse_args()


def check_hub_files(artifact_names: list[str]) -> None:
    from huggingface_hub import HfApi

    expected = {get_artifact(name).filename for name in artifact_names}
    info = HfApi().model_info(HF_REPO_ID, files_metadata=False)
    available = {sibling.rfilename for sibling in info.siblings}
    missing = sorted(expected - available)
    if missing:
        raise SystemExit(
            f"Missing expected files in {HF_REPO_ID}: {', '.join(missing)}"
        )

    print(f"OK: {HF_REPO_ID} contains {', '.join(sorted(expected))}")


def main() -> None:
    args = parse_args()
    artifact_names = (
        [args.artifact] if args.artifact else [a.name for a in iter_artifacts()]
    )

    if args.check_only:
        check_hub_files(artifact_names)
        return

    if args.artifact:
        from models.latinx.artifacts import download_artifact

        paths = {
            args.artifact: download_artifact(args.artifact, force_download=args.force)
        }
    else:
        paths = download_all_artifacts(force_download=args.force)

    for name, path in paths.items():
        resolved = Path(path)
        size_mb = resolved.stat().st_size / 1024 / 1024
        print(f"{name}: {resolved} ({size_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
