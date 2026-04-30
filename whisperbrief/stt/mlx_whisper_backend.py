"""mlx-whisper backend (Apple Silicon). Preferred on macOS arm64.

Note: `mlx-whisper` accepts numpy arrays via its `transcribe(audio=...)` API.
This backend is a thin wrapper. Untestable from a Linux dev box; surface tested
by integration on macOS.
"""
from __future__ import annotations

import numpy as np

from whisperbrief.stt.base import SttBackend, TranscribeResult

try:
    import mlx_whisper  # type: ignore
except ImportError as e:  # pragma: no cover - import-guarded
    raise ImportError("mlx-whisper not installed. `pip install mlx-whisper`.") from e


class Backend(SttBackend):
    def __init__(self) -> None:
        self._model_repo: str | None = None

    @property
    def name(self) -> str:
        return "mlx_whisper"

    def load(self, model_name: str, compute_type: str = "auto") -> None:
        # mlx-whisper resolves models by HF repo id, e.g. "mlx-community/whisper-large-v3-turbo".
        if "/" in model_name:
            self._model_repo = model_name
        else:
            self._model_repo = f"mlx-community/whisper-{model_name}"

    def transcribe_array(
        self,
        pcm: np.ndarray,
        sample_rate: int,
        *,
        language: str | None = None,
    ) -> TranscribeResult:
        if self._model_repo is None:
            raise RuntimeError("backend not loaded; call load() first")
        pcm = self._validate_pcm(pcm)
        if sample_rate != 16000:
            raise ValueError(f"mlx-whisper expects 16 kHz; got {sample_rate}")

        result = mlx_whisper.transcribe(
            pcm,
            path_or_hf_repo=self._model_repo,
            language=language,
            condition_on_previous_text=False,
        )
        text = (result.get("text") or "").strip()
        segments = [
            (float(s["start"]), float(s["end"]), s["text"])
            for s in result.get("segments", [])
        ]
        return TranscribeResult(
            text=text, segments=segments, language=result.get("language")
        )

    def unload(self) -> None:
        self._model_repo = None
