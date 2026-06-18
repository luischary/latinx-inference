"""Small platform-specific helpers for LatinX inference."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_WINDOWS_DLL_HANDLES: list[object] = []


def setup_windows_ffmpeg_dlls() -> Path | None:
    """Register FFmpeg shared-library directories on Windows.

    TorchCodec/Torchaudio may need FFmpeg shared-library DLLs to be visible
    before their extension modules are loaded. On non-Windows platforms this is
    a no-op. On Windows, the function first honors ``FFMPEG_SHARED_PATH`` and
    then checks a few common install locations documented in the README.

    Returns the directory that was registered, or ``None`` when no candidate was
    found. Missing FFmpeg is not raised here so commands that do not save/load
    audio can still run; audio operations should surface a user-facing hint if
    TorchCodec later fails to load the DLLs.
    """

    if sys.platform != "win32":
        return None

    candidates: list[Path] = []
    custom_path = os.environ.get("FFMPEG_SHARED_PATH")
    if custom_path:
        candidates.append(Path(custom_path).expanduser())

    candidates.extend(
        [
            Path(r"C:/ffmpeg_shared/bin"),
            Path(r"C:/ffmpeg/bin"),
            Path.home() / "ffmpeg" / "bin",
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            handle = os.add_dll_directory(str(candidate))
            # Keep the handle alive for the process lifetime. If it is garbage
            # collected or closed, Windows removes the directory from the DLL
            # search path again.
            _WINDOWS_DLL_HANDLES.append(handle)
            return candidate

    return None


def windows_audio_dependency_hint(exc: BaseException) -> str | None:
    """Return a concise Windows FFmpeg hint for TorchCodec/Torchaudio errors."""

    if sys.platform != "win32":
        return None

    message = str(exc).lower()
    markers = ("torchcodec", "ffmpeg", ".dll", "load_library")
    if not any(marker in message for marker in markers):
        return None

    return (
        "Audio saving/loading failed on Windows, likely because TorchCodec could "
        "not find FFmpeg shared-library DLLs. Install the FFmpeg Release Full "
        "Shared build and set FFMPEG_SHARED_PATH to its bin directory, for "
        "example: set FFMPEG_SHARED_PATH=C:\\ffmpeg_shared\\bin. See the "
        "Windows prerequisites/troubleshooting section in README.md."
    )
