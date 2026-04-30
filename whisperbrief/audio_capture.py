"""Audio capture: sounddevice -> bounded PCM queue.

The sounddevice callback NEVER blocks. On full queue, oldest frame is dropped
and a counter is incremented (surfaced in the UI banner). Each frame is a
1-D float32 numpy array of `chunk_seconds * sample_rate` samples (mono, 16 kHz).

Memory contract: nothing is ever written to disk. Frames live in RAM only and
are dereferenced as soon as the STT worker pulls them.
"""
from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AudioFrame:
    seq: int
    pcm: np.ndarray  # float32, mono, 16 kHz
    t_start: float  # seconds since session start
    t_end: float


class AudioCaptureError(RuntimeError):
    pass


class AudioCapture:
    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_seconds: float = 30.0,
        device: str | int | None = None,
        queue_max: int = 4,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_samples = int(round(chunk_seconds * sample_rate))
        self.device = device if device != "default" else None
        self._frames: queue.Queue[AudioFrame] = queue.Queue(maxsize=queue_max)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_lock = threading.Lock()
        self._seq = 0
        self._t_cursor = 0.0  # seconds of audio emitted so far
        self._stream = None
        self._stop_event = threading.Event()
        self._dropped_callback = lambda n: None

    @property
    def queue(self) -> queue.Queue[AudioFrame]:
        return self._frames

    def set_drop_callback(self, fn) -> None:
        self._dropped_callback = fn

    def start(self) -> None:
        try:
            import sounddevice as sd  # imported lazily so non-audio tests don't need it
        except (ImportError, OSError) as e:  # OSError when PortAudio missing
            raise AudioCaptureError(
                f"sounddevice unavailable: {e}. Install PortAudio."
            ) from e

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                device=self.device,
                callback=self._callback,
                blocksize=0,  # let PortAudio choose
            )
            self._stream.start()
        except Exception as e:
            raise AudioCaptureError(
                f"failed to open audio device: {e}. "
                "Grant microphone access in System Settings → Privacy & Security → Microphone."
            ) from e

    def stop(self) -> None:
        self._stop_event.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # best-effort cleanup
                logger.exception("error closing audio stream")
            self._stream = None
        # Flush any remaining buffer as a final partial frame.
        with self._buffer_lock:
            if self._buffer.size > 0:
                self._emit_frame(self._buffer)
                self._buffer = np.zeros(0, dtype=np.float32)

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.debug("sounddevice status: %s", status)
        if self._stop_event.is_set():
            return
        # indata is (frames, channels) float32
        mono = indata[:, 0].copy()  # detach from PortAudio's buffer
        with self._buffer_lock:
            self._buffer = np.concatenate([self._buffer, mono]) if self._buffer.size else mono
            while self._buffer.size >= self.chunk_samples:
                pcm = self._buffer[: self.chunk_samples]
                self._buffer = self._buffer[self.chunk_samples :]
                self._emit_frame(pcm)

    def _emit_frame(self, pcm: np.ndarray) -> None:
        duration = pcm.size / self.sample_rate
        t_start = self._t_cursor
        t_end = t_start + duration
        self._t_cursor = t_end
        frame = AudioFrame(seq=self._seq, pcm=pcm, t_start=t_start, t_end=t_end)
        self._seq += 1
        try:
            self._frames.put_nowait(frame)
        except queue.Full:
            # Drop oldest, push new.
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frames.put_nowait(frame)
                self._dropped_callback(1)
            except queue.Full:
                self._dropped_callback(1)

    # Test helper: synthetic audio injection without a real device.
    def inject_for_test(self, pcm: np.ndarray) -> None:
        with self._buffer_lock:
            self._buffer = np.concatenate([self._buffer, pcm.astype(np.float32)]) if self._buffer.size else pcm.astype(np.float32)
            while self._buffer.size >= self.chunk_samples:
                chunk = self._buffer[: self.chunk_samples]
                self._buffer = self._buffer[self.chunk_samples :]
                self._emit_frame(chunk)
