"""Auto-select an STT backend.

Selection order for `auto`:
  1. mlx_whisper       (Apple Silicon, fastest)
  2. faster_whisper    (cross-platform CTranslate2)
  3. whisper_cpp       (subprocess fallback)
"""
from __future__ import annotations

import importlib
import platform

from whisperbrief.stt.base import SttBackend

_BACKEND_MODULES = {
    "mlx": "whisperbrief.stt.mlx_whisper_backend",
    "faster_whisper": "whisperbrief.stt.faster_whisper_backend",
    "whisper_cpp": "whisperbrief.stt.whisper_cpp_backend",
}

_AUTO_ORDER_APPLE_SILICON = ["mlx", "faster_whisper", "whisper_cpp"]
_AUTO_ORDER_OTHER = ["faster_whisper", "whisper_cpp"]


def _auto_order() -> list[str]:
    is_mac_arm = platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")
    return _AUTO_ORDER_APPLE_SILICON if is_mac_arm else _AUTO_ORDER_OTHER


def _instantiate(name: str) -> SttBackend:
    module_path = _BACKEND_MODULES[name]
    module = importlib.import_module(module_path)
    return module.Backend()


def select_backend(preference: str = "auto") -> SttBackend:
    if preference != "auto":
        if preference not in _BACKEND_MODULES:
            raise ValueError(f"unknown stt backend: {preference!r}")
        return _instantiate(preference)

    last_err: Exception | None = None
    for name in _auto_order():
        try:
            return _instantiate(name)
        except (ImportError, ModuleNotFoundError) as e:
            last_err = e
            continue
    raise RuntimeError(
        "No STT backend available. Install one of: "
        "mlx-whisper (mac), faster-whisper (linux/intel-mac), or whisper.cpp."
    ) from last_err
