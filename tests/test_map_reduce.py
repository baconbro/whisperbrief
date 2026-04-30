from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock

from whisperbrief.config import load_config
from whisperbrief.state import Chunk
from whisperbrief.summarizer import map_reduce
from whisperbrief.summarizer.facts import FactsSidecar


def _chunks(n: int, dur: float = 30.0):
    return [
        Chunk(seq=i, t_start=i * dur, t_end=(i + 1) * dur, text=f"text-{i}")
        for i in range(n)
    ]


def test_chunk_segments_short_meeting_one_segment():
    chunks = _chunks(4)  # 2 minutes
    segs = map_reduce.chunk_segments(chunks, segment_seconds=1200, overlap_seconds=120)
    assert len(segs) == 1
    assert segs[0].chunks == chunks


def test_chunk_segments_long_meeting_overlaps():
    # 90 minutes at 30s/chunk = 180 chunks
    chunks = _chunks(180)
    segs = map_reduce.chunk_segments(chunks, segment_seconds=1200, overlap_seconds=120)
    # Expect ~5 segments for 90 min with 20-min windows + 2-min overlap
    assert 4 <= len(segs) <= 6
    # Adjacent segments should share boundary chunks (overlap)
    for a, b in zip(segs, segs[1:]):
        a_seqs = {c.seq for c in a.chunks}
        b_seqs = {c.seq for c in b.chunks}
        assert a_seqs & b_seqs, "expected overlap between adjacent segments"


def test_build_final_short_meeting_uses_single_pass(tmp_path, monkeypatch):
    cfg = load_config(_write_default_config(tmp_path))
    chunks = _chunks(4)
    fake_ollama = MagicMock()
    fake_ollama.chat.return_value = "FAKE_FINAL_MARKDOWN"

    md = map_reduce.build_final_markdown(
        cfg, fake_ollama, chunks, FactsSidecar(),
        title="t", when=datetime(2026, 1, 1),
    )
    assert md == "FAKE_FINAL_MARKDOWN"
    # single-pass = one chat call
    assert fake_ollama.chat.call_count == 1


def test_build_final_long_meeting_uses_map_reduce(tmp_path, monkeypatch):
    cfg = load_config(_write_default_config(tmp_path))
    chunks = _chunks(180)  # 90 minutes — over the 1h threshold

    n_segs = len(map_reduce.chunk_segments(
        chunks,
        cfg.summarizer.segment_seconds,
        cfg.summarizer.segment_overlap_seconds,
    ))
    assert n_segs >= 4  # sanity: 90 min should produce multiple segments

    fake_ollama = MagicMock()
    # n_segs segment-summary calls, then one reduce call.
    fake_ollama.chat.side_effect = [f"seg-{i}" for i in range(n_segs)] + ["REDUCED"]

    md = map_reduce.build_final_markdown(
        cfg, fake_ollama, chunks, FactsSidecar(),
        title="t", when=datetime(2026, 1, 1),
    )
    assert md == "REDUCED"
    assert fake_ollama.chat.call_count == n_segs + 1


def test_fallback_facts_only_markdown_has_required_sections():
    facts = FactsSidecar()
    facts.merge_decisions(["Approved Q3 budget."])
    chunks = _chunks(4)
    md = map_reduce.fallback_facts_only_markdown(
        facts, chunks, title="standup", when=datetime(2026, 1, 1)
    )
    assert "# standup — 2026-01-01" in md
    assert "## Decisions" in md
    assert "Approved Q3 budget" in md
    assert "## Action items" in md
    assert "## Open questions" in md
    assert "## Key numbers" in md


def _write_default_config(tmp_path):
    cfg_path = tmp_path / "config.toml"
    from whisperbrief.config import DEFAULT_CONFIG_TOML
    cfg_path.write_text(DEFAULT_CONFIG_TOML)
    return cfg_path
