"""Shared state — RollingState, Chunk, status enums. Thread-safe accessors."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

Status = Literal["IDLE", "RUNNING", "STT_DEAD", "OLLAMA_DOWN", "STOPPING", "STOPPED"]


@dataclass(frozen=True)
class Chunk:
    seq: int
    t_start: float  # seconds since session start
    t_end: float
    text: str


@dataclass
class _Counters:
    dropped_audio_frames: int = 0
    transcribe_failures: int = 0
    ollama_failures: int = 0
    last_chunk_at: float = 0.0  # monotonic
    last_anchor_update_at: float = 0.0


class RollingState:
    """Thread-safe shared state for the live session.

    All transcript chunk text and audio buffers live here in RAM only.
    Wiped on `reset()` after the final summary is written.
    """

    def __init__(self, recent_context_chunks: int) -> None:
        self._lock = threading.RLock()
        self.session_started_at: float = 0.0
        self.anchor_md: str = ""
        self.facts_rendered_md: str = ""
        # The complete chunk history for the session (RAM only, never disk).
        # Required by the long-meeting map-reduce pass on stop.
        self.all_chunks: list[Chunk] = []
        self.recent_chunks: deque[Chunk] = deque(maxlen=recent_context_chunks)
        self.pending: list[Chunk] = []
        self.iter_count: int = 0
        self.status: Status = "IDLE"
        self.banner: str = ""
        self.counters = _Counters()

    # --- mutation under lock -------------------------------------------------

    def start(self) -> None:
        with self._lock:
            self.session_started_at = time.time()
            self.status = "RUNNING"

    def add_chunk(self, chunk: Chunk) -> None:
        with self._lock:
            self.all_chunks.append(chunk)
            self.recent_chunks.append(chunk)
            self.pending.append(chunk)
            self.counters.last_chunk_at = time.monotonic()

    def take_pending(self) -> list[Chunk]:
        with self._lock:
            out, self.pending = self.pending, []
            return out

    def update_anchor(self, anchor_md: str, facts_rendered_md: str) -> None:
        with self._lock:
            self.anchor_md = anchor_md
            self.facts_rendered_md = facts_rendered_md
            self.iter_count += 1
            self.counters.last_anchor_update_at = time.monotonic()

    def set_status(self, status: Status, banner: str = "") -> None:
        with self._lock:
            self.status = status
            if banner:
                self.banner = banner

    def incr_dropped_audio(self, n: int = 1) -> None:
        with self._lock:
            self.counters.dropped_audio_frames += n

    # --- read-only snapshots -------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "anchor_md": self.anchor_md,
                "facts_rendered_md": self.facts_rendered_md,
                "iter_count": self.iter_count,
                "status": self.status,
                "banner": self.banner,
                "n_chunks": len(self.all_chunks),
                "dropped_audio_frames": self.counters.dropped_audio_frames,
                "duration_s": (time.time() - self.session_started_at) if self.session_started_at else 0.0,
            }

    def all_chunks_view(self) -> list[Chunk]:
        with self._lock:
            return list(self.all_chunks)

    def recent_view(self) -> list[Chunk]:
        with self._lock:
            return list(self.recent_chunks)

    # --- privacy-critical: wipe in-memory state ------------------------------

    def reset(self) -> None:
        """Wipe all in-memory transcript/summary state. Called after final write."""
        with self._lock:
            self.all_chunks.clear()
            self.recent_chunks.clear()
            self.pending.clear()
            self.anchor_md = ""
            self.facts_rendered_md = ""
            self.iter_count = 0
            self.status = "STOPPED"
