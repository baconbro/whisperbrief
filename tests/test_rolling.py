from __future__ import annotations

import json
import time
from unittest.mock import MagicMock

from whisperbrief.config import DEFAULT_CONFIG_TOML, load_config
from whisperbrief.state import Chunk, RollingState
from whisperbrief.summarizer.facts import FactsSidecar
from whisperbrief.summarizer.rolling import RollingSummarizer


def _cfg(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(DEFAULT_CONFIG_TOML)
    return load_config(cfg_path)


def _facts_json(decisions=None, actions=None, qs=None, ns=None) -> str:
    return json.dumps({
        "decisions": decisions or [],
        "action_items": actions or [],
        "open_questions": qs or [],
        "key_numbers": ns or [],
    })


def test_facts_extracted_and_anchor_updated_after_k_chunks(tmp_path):
    cfg = _cfg(tmp_path)
    state = RollingState(recent_context_chunks=cfg.summarizer.recent_context_chunks)
    state.start()
    facts = FactsSidecar()

    fake_ollama = MagicMock()
    # Alternates: facts JSON, then anchor markdown.
    fake_ollama.chat.side_effect = [
        _facts_json(decisions=["Ship Friday."]),
        "## Context\nFirst anchor.\n",
    ]

    summarizer = RollingSummarizer(cfg, state, facts, fake_ollama)
    summarizer.start()
    try:
        # Default cadence is 2 — feed 2 chunks
        state.add_chunk(Chunk(seq=0, t_start=0, t_end=30, text="hello"))
        state.add_chunk(Chunk(seq=1, t_start=30, t_end=60, text="world"))
        # Wait for the worker loop to pick them up
        deadline = time.time() + 5
        while time.time() < deadline and state.iter_count < 1:
            time.sleep(0.1)
    finally:
        summarizer.stop()

    assert state.iter_count == 1
    assert "First anchor" in state.anchor_md
    assert facts.decisions == ["Ship Friday."]


def test_facts_are_append_only_across_iterations(tmp_path):
    cfg = _cfg(tmp_path)
    state = RollingState(recent_context_chunks=cfg.summarizer.recent_context_chunks)
    state.start()
    facts = FactsSidecar()

    fake_ollama = MagicMock()
    # Iter 1: extract decision A, anchor v1.
    # Iter 2: extract decision B, anchor v2 (which "forgets" A in the prose).
    # We assert that the FACTS sidecar still contains BOTH decisions —
    # this is what makes the iterative-anchor non-lossy.
    fake_ollama.chat.side_effect = [
        _facts_json(decisions=["Decision A"]),
        "anchor v1 mentions A",
        _facts_json(decisions=["Decision B"]),
        "anchor v2 only mentions B",
    ]

    summarizer = RollingSummarizer(cfg, state, facts, fake_ollama)
    summarizer.start()
    try:
        state.add_chunk(Chunk(seq=0, t_start=0, t_end=30, text="x"))
        state.add_chunk(Chunk(seq=1, t_start=30, t_end=60, text="x"))
        deadline = time.time() + 5
        while time.time() < deadline and state.iter_count < 1:
            time.sleep(0.1)
        state.add_chunk(Chunk(seq=2, t_start=60, t_end=90, text="x"))
        state.add_chunk(Chunk(seq=3, t_start=90, t_end=120, text="x"))
        deadline = time.time() + 5
        while time.time() < deadline and state.iter_count < 2:
            time.sleep(0.1)
    finally:
        summarizer.stop()

    assert state.iter_count == 2
    assert "Decision A" in facts.decisions
    assert "Decision B" in facts.decisions
    assert state.anchor_md == "anchor v2 only mentions B"
