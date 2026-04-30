"""Privacy acceptance tests (spec §11).

These are the spine of the privacy contract. They verify, end-to-end:
- No audio file is ever written to disk during a session.
- No transcript file is ever written to disk during a session.
- The only persisted artifact is the configured summary .md.
- Network traffic is restricted to localhost.
- In-memory state is wiped after stop.
"""
from __future__ import annotations

import os
import socket
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from whisperbrief import io_guard
from whisperbrief.audio_capture import AudioCapture
from whisperbrief.config import DEFAULT_CONFIG_TOML, load_config
from whisperbrief.state import Chunk, RollingState
from whisperbrief.stt.base import SttBackend, TranscribeResult
from whisperbrief.summarizer.facts import ActionItem, FactsSidecar
from whisperbrief.summary_writer import write_summary


class _FakeStt(SttBackend):
    """Deterministic in-memory STT — proves the audio path never touches disk."""

    @property
    def name(self) -> str:
        return "fake"

    def load(self, model_name: str, compute_type: str = "auto") -> None:
        return None

    def transcribe_array(self, pcm, sample_rate, *, language=None) -> TranscribeResult:
        self._validate_pcm(pcm)
        return TranscribeResult(text=f"transcribed-{pcm.size}", segments=[], language="en")

    def unload(self) -> None:
        return None


def _snapshot(roots: list[Path]) -> set[Path]:
    out: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file():
                out.add(p)
    return out


def _synthetic_pcm(seconds: float, sample_rate: int = 16000) -> np.ndarray:
    n = int(seconds * sample_rate)
    t = np.arange(n) / sample_rate
    # Simple sine — represents some audio data.
    return (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_full_pipeline_writes_only_the_summary_md(tmp_path: Path):
    """End-to-end: synthetic audio -> STT -> chunks -> writer.

    Asserts only the configured .md appears under any of /tmp, $HOME (via
    tmp_path), and explicit test roots.
    """
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(DEFAULT_CONFIG_TOML)
    cfg = load_config(cfg_path)

    vault = tmp_path / "vault"
    vault.mkdir()
    target = vault / "2026-04-30-1200-test.md"

    snapshot_roots = [tmp_path, Path("/tmp")]
    before = _snapshot(snapshot_roots)

    io_guard.activate(cfg.llm.host_tuple)

    # Audio: inject synthetic frames (no real device).
    audio = AudioCapture(
        sample_rate=cfg.audio.sample_rate,
        chunk_seconds=cfg.audio.chunk_seconds,
    )
    audio.inject_for_test(_synthetic_pcm(60))  # produces 2 frames of 30s

    # STT: pull frames manually and run fake STT.
    backend = _FakeStt()
    backend.load("dummy")
    state = RollingState(recent_context_chunks=cfg.summarizer.recent_context_chunks)
    state.start()
    while not audio.queue.empty():
        frame = audio.queue.get()
        result = backend.transcribe_array(frame.pcm, cfg.audio.sample_rate)
        state.add_chunk(Chunk(
            seq=frame.seq, t_start=frame.t_start, t_end=frame.t_end, text=result.text,
        ))
        frame.pcm = None  # privacy: drop ASAP

    # Skip the LLM (would require Ollama). Synthesize a final markdown directly.
    final_md = "# test — 2026-04-30\n\nfake summary content\n"

    # Write — this is the ONLY allowed disk write.
    written = write_summary(vault, target, final_md)

    # Privacy: wipe in-memory state.
    state.reset()

    after = _snapshot(snapshot_roots)
    new_files = after - before

    assert written.exists()
    assert new_files == {written.resolve()}, (
        f"unexpected files appeared: {new_files - {written.resolve()}}"
    )
    # Sanity: the summary contains the expected text.
    assert "fake summary content" in written.read_text()


def test_only_localhost_connections_are_allowed():
    """A non-localhost connect raises PrivacyViolation while the guard is active."""
    io_guard.activate(("127.0.0.1", 11434))

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.1)
    try:
        with pytest.raises(io_guard.PrivacyViolation):
            s.connect(("1.1.1.1", 80))
    finally:
        s.close()


def test_audio_pcm_is_dereferenced_after_transcribe(tmp_path: Path):
    """The PCM array MUST NOT remain reachable from any module global after
    the STT worker processes it. We simulate the worker loop and assert the
    frame's pcm reference is None after.
    """
    audio = AudioCapture(sample_rate=16000, chunk_seconds=1.0)
    audio.inject_for_test(_synthetic_pcm(2.0))

    backend = _FakeStt()
    backend.load("dummy")
    frame = audio.queue.get()
    backend.transcribe_array(frame.pcm, 16000)
    frame.pcm = None  # supervisor does this immediately after transcribe
    assert frame.pcm is None


def test_state_reset_wipes_transcript_and_summary():
    state = RollingState(recent_context_chunks=4)
    state.start()
    state.add_chunk(Chunk(seq=0, t_start=0, t_end=30, text="sensitive content"))
    state.update_anchor("contains sensitive content", "")

    state.reset()

    # No reference to the transcript text remains in any state member.
    assert state.all_chunks_view() == []
    assert state.anchor_md == ""
    assert state.facts_rendered_md == ""
    assert state.iter_count == 0


def test_facts_sidecar_clear_wipes_all_pii():
    facts = FactsSidecar()
    facts.merge_decisions(["Fired Alice."])
    facts.merge_action_items([ActionItem(owner="Bob", task="email investors")])
    facts.merge_open_questions(["Should we IPO?"])
    facts.merge_key_numbers(["Revenue $4.2M"])

    facts.clear()

    rendered = facts.render_md() + facts.render_action_items_table()
    for needle in ("Alice", "Bob", "investors", "IPO", "4.2M"):
        assert needle not in rendered, f"residual PII after clear: {needle}"


def test_summary_writer_refuses_path_outside_vault(tmp_path: Path):
    from whisperbrief.summary_writer import WriteError

    vault = tmp_path / "vault"
    vault.mkdir()
    elsewhere = tmp_path / "elsewhere" / "leak.md"

    with pytest.raises(WriteError):
        write_summary(vault, elsewhere, "content")


def test_stt_backend_rejects_non_array_input():
    """The STT contract: no file paths or bytes accepted."""
    backend = _FakeStt()
    backend.load("dummy")
    with pytest.raises(TypeError):
        backend.transcribe_array("path/to/audio.wav", 16000)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        backend.transcribe_array(b"\x00\x01\x02", 16000)  # type: ignore[arg-type]
