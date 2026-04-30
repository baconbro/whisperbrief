"""STT worker thread + heartbeat-based restart policy.

Pulls audio frames from the AudioCapture queue, runs the STT backend, pushes
chunks into the RollingState. If the STT backend crashes, attempts ONE restart
with a smaller model; on second failure marks the session STT_DEAD.
"""
from __future__ import annotations

import logging
import queue
import threading
import time

from whisperbrief.audio_capture import AudioCapture
from whisperbrief.config import Config
from whisperbrief.state import Chunk, RollingState
from whisperbrief.stt.base import SttBackend

logger = logging.getLogger(__name__)

# Fallback model to try if the configured model crashes the backend.
_FALLBACK_MODEL = "small"


class SttSupervisor:
    def __init__(
        self,
        cfg: Config,
        state: RollingState,
        audio: AudioCapture,
        backend: SttBackend,
    ) -> None:
        self.cfg = cfg
        self.state = state
        self.audio = audio
        self.backend = backend
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._restart_attempted = False

    def start(self) -> None:
        self.backend.load(self.cfg.stt.model, compute_type=self.cfg.stt.compute_type)
        self._thread = threading.Thread(target=self._run, name="stt-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        try:
            self.backend.unload()
        except Exception:  # best-effort
            logger.exception("error unloading stt backend")

    def _run(self) -> None:
        seq = 0
        sr = self.cfg.audio.sample_rate
        while not self._stop.is_set():
            try:
                frame = self.audio.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                result = self.backend.transcribe_array(frame.pcm, sample_rate=sr)
            except Exception as e:
                logger.warning("stt error on seq=%d: %s", frame.seq, e)
                if self._handle_stt_failure(e):
                    continue
                else:
                    return  # mark dead and exit
            finally:
                # Drop reference to PCM ASAP — privacy contract.
                frame.pcm = None  # type: ignore[assignment]

            text = (result.text or "").strip()
            if not text:
                continue
            chunk = Chunk(
                seq=seq,
                t_start=frame.t_start,
                t_end=frame.t_end,
                text=text,
            )
            seq += 1
            self.state.add_chunk(chunk)

    def _handle_stt_failure(self, err: Exception) -> bool:
        """Return True if we recovered (continue running), False if we gave up."""
        self.state.counters.transcribe_failures += 1
        if self._restart_attempted:
            self.state.set_status(
                "STT_DEAD",
                banner=f"STT failed twice ({err}); stopping capture.",
            )
            return False
        self._restart_attempted = True
        try:
            self.backend.unload()
            time.sleep(0.5)
            self.backend.load(_FALLBACK_MODEL, compute_type="auto")
            self.state.set_status("RUNNING", banner=f"STT restarted on smaller model ({_FALLBACK_MODEL})")
            return True
        except Exception as restart_err:
            logger.error("stt restart failed: %s", restart_err)
            self.state.set_status("STT_DEAD", banner=f"STT restart failed: {restart_err}")
            return False
