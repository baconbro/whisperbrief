"""STT backend abstraction.

Hard contract: `transcribe_array` accepts only `np.ndarray` (float32 mono).
No path/bytes overloads. Backends that internally need a file path must use
stdin piping, never `tempfile`. Enforced by the `io_guard` module.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TranscribeResult:
    text: str
    segments: list[tuple[float, float, str]]  # (t_start, t_end, text)
    language: str | None


class SttBackend(ABC):
    @abstractmethod
    def load(self, model_name: str, compute_type: str = "auto") -> None: ...

    @abstractmethod
    def transcribe_array(
        self,
        pcm: np.ndarray,
        sample_rate: int,
        *,
        language: str | None = None,
    ) -> TranscribeResult: ...

    @abstractmethod
    def unload(self) -> None: ...

    @property
    @abstractmethod
    def name(self) -> str: ...

    @staticmethod
    def _validate_pcm(pcm: np.ndarray) -> np.ndarray:
        if not isinstance(pcm, np.ndarray):
            raise TypeError("transcribe_array accepts only numpy.ndarray, no file paths")
        if pcm.ndim != 1:
            raise ValueError(f"PCM must be 1-D mono, got shape {pcm.shape}")
        if pcm.dtype != np.float32:
            pcm = pcm.astype(np.float32)
        return pcm
