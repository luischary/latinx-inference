"""Small platform-specific helpers for LatinX inference."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_WINDOWS_DLL_HANDLES: list[object] = []
_FFMPEG_SHARED_DLL_PATTERNS = ("avcodec*.dll", "avformat*.dll", "avutil*.dll")


def _normalize_windows_env_path(path_value: str) -> str:
    """Normalize a user-provided Windows/Git-Bash path string.

    Git Bash users often write paths as ``/c/ffmpeg_shared/bin``. Native
    Windows Python APIs such as ``os.add_dll_directory`` expect a Windows-style
    path, so convert the MSYS-style prefix before building a ``Path`` object.
    """

    value = path_value.strip().strip('"').strip("'")
    if len(value) >= 3 and value[0] == "/" and value[2] == "/" and value[1].isalpha():
        return f"{value[1].upper()}:{value[2:]}"
    return value


def _candidate_bin_dirs(path_value: str) -> list[Path]:
    """Return possible FFmpeg ``bin`` directories for an env-var value."""

    normalized = Path(_normalize_windows_env_path(path_value)).expanduser()
    candidates = [normalized]
    if normalized.name.lower() != "bin":
        candidates.append(normalized / "bin")
    return candidates


def _looks_like_ffmpeg_shared_bin(path: Path) -> bool:
    """Return True when ``path`` appears to contain FFmpeg shared DLLs."""

    if not path.is_dir():
        return False
    return all(any(path.glob(pattern)) for pattern in _FFMPEG_SHARED_DLL_PATTERNS)


def setup_windows_ffmpeg_dlls() -> Path | None:
    """Register FFmpeg shared-library directories on Windows.

    TorchCodec/Torchaudio may need FFmpeg shared-library DLLs to be visible
    before their extension modules are loaded. On non-Windows platforms this is
    a no-op. On Windows, the function first honors ``FFMPEG_SHARED_PATH`` and
    then checks a few common install locations documented in the README.

    ``FFMPEG_SHARED_PATH`` can point either to the FFmpeg ``bin`` directory or
    to the FFmpeg installation root. Git Bash-style values such as
    ``/c/ffmpeg_shared/bin`` are normalized before use.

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
        candidates.extend(_candidate_bin_dirs(custom_path))

    candidates.extend(
        [
            Path(r"C:/ffmpeg_shared/bin"),
            Path(r"C:/ffmpeg/bin"),
            Path.home() / "ffmpeg_shared" / "bin",
            Path.home() / "ffmpeg" / "bin",
        ]
    )

    seen: set[str] = set()
    for candidate in candidates:
        candidate_key = str(candidate).lower()
        if candidate_key in seen:
            continue
        seen.add(candidate_key)

        # Do not accept any directory that merely exists. Static/essentials
        # builds can provide ffmpeg.exe without the DLLs TorchCodec needs.
        if _looks_like_ffmpeg_shared_bin(candidate):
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
        "example: set FFMPEG_SHARED_PATH=C:\\ffmpeg_shared\\bin or, in Git "
        "Bash, export FFMPEG_SHARED_PATH='C:/ffmpeg_shared/bin'. See the "
        "Windows prerequisites/troubleshooting section in README.md."
    )
