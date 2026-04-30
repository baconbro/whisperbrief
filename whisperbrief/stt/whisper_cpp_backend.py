"""whisper.cpp subprocess fallback.

Pipes 16-bit PCM via stdin to the `whisper` binary using `--samples -`.
Never writes a tempfile (privacy contract).

Requires the `whisper-cli` (or `main`) binary from whisper.cpp on PATH and a
`.bin` model file resolvable by `--model`. This backend is a last resort; on
macOS prefer `mlx_whisper`, on Linux prefer `faster_whisper`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import ClassVar

import numpy as np

from whisperbrief.stt.base import SttBackend, TranscribeResult


def _find_binary() -> str:
    for name in ("whisper-cli", "whisper"):
        path = shutil.which(name)
        if path:
            return path
    raise ImportError(
        "whisper.cpp binary not found on PATH (looked for `whisper-cli`, `whisper`)."
    )


class Backend(SttBackend):
    _MODEL_ENV: ClassVar[str] = "WHISPERBRIEF_WHISPER_CPP_MODEL"

    def __init__(self) -> None:
        self._binary = _find_binary()
        self._model_path: str | None = None

    @property
    def name(self) -> str:
        return "whisper_cpp"

    def load(self, model_name: str, compute_type: str = "auto") -> None:
        # User must supply a path to a .bin model via env var or absolute path.
        if os.path.isabs(model_name) and os.path.exists(model_name):
            self._model_path = model_name
            return
        env_path = os.environ.get(self._MODEL_ENV)
        if env_path and os.path.exists(env_path):
            self._model_path = env_path
            return
        raise FileNotFoundError(
            f"whisper.cpp model not found. Set {self._MODEL_ENV} to a .bin model path, "
            f"or set [stt] model to an absolute path in config."
        )

    def transcribe_array(
        self,
        pcm: np.ndarray,
        sample_rate: int,
        *,
        language: str | None = None,
    ) -> TranscribeResult:
        if self._model_path is None:
            raise RuntimeError("backend not loaded; call load() first")
        pcm = self._validate_pcm(pcm)
        if sample_rate != 16000:
            raise ValueError(f"whisper.cpp expects 16 kHz; got {sample_rate}")

        # Convert float32 [-1, 1] to int16 PCM bytes.
        pcm_i16 = np.clip(pcm * 32768.0, -32768, 32767).astype(np.int16).tobytes()

        cmd = [
            self._binary,
            "--model", self._model_path,
            "--no-prints",
            "--output-json", "-",
            "--samples", "-",
        ]
        if language:
            cmd += ["--language", language]

        proc = subprocess.run(
            cmd,
            input=pcm_i16,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"whisper.cpp failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')[:500]}"
            )
        try:
            data = json.loads(proc.stdout.decode("utf-8"))
        except json.JSONDecodeError as e:
            raise RuntimeError(f"whisper.cpp produced invalid JSON: {e}") from e

        segments = [
            (float(s.get("from", 0)) / 1000.0, float(s.get("to", 0)) / 1000.0, s.get("text", ""))
            for s in data.get("transcription", [])
        ]
        text = " ".join(s[2].strip() for s in segments).strip()
        return TranscribeResult(text=text, segments=segments, language=data.get("language"))

    def unload(self) -> None:
        self._model_path = None
