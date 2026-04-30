"""faster-whisper backend (CTranslate2). Cross-platform; default on Linux/Intel-Mac."""
from __future__ import annotations

import numpy as np

from whisperbrief.stt.base import SttBackend, TranscribeResult

try:
    from faster_whisper import WhisperModel  # type: ignore
except ImportError as e:  # pragma: no cover - import-guarded
    raise ImportError("faster-whisper not installed. `pip install faster-whisper`.") from e


class Backend(SttBackend):
    def __init__(self) -> None:
        self._model: WhisperModel | None = None
        self._model_name: str = ""

    @property
    def name(self) -> str:
        return "faster_whisper"

    def load(self, model_name: str, compute_type: str = "auto") -> None:
        # faster-whisper's "auto" maps to int8 on CPU, float16 on CUDA.
        ct = compute_type if compute_type != "auto" else "auto"
        self._model = WhisperModel(model_name, compute_type=ct)
        self._model_name = model_name

    def transcribe_array(
        self,
        pcm: np.ndarray,
        sample_rate: int,
        *,
        language: str | None = None,
    ) -> TranscribeResult:
        if self._model is None:
            raise RuntimeError("backend not loaded; call load() first")
        pcm = self._validate_pcm(pcm)
        if sample_rate != 16000:
            raise ValueError(f"faster-whisper expects 16 kHz; got {sample_rate}")

        segments_iter, info = self._model.transcribe(
            pcm,
            language=language,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        segments = [(float(s.start), float(s.end), s.text) for s in segments_iter]
        text = " ".join(s[2].strip() for s in segments).strip()
        return TranscribeResult(text=text, segments=segments, language=info.language)

    def unload(self) -> None:
        self._model = None
