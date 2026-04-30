"""Long-meeting final pass: 20-min segments with 2-min overlap, dedup'd reduce."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from whisperbrief.config import Config
from whisperbrief.state import Chunk
from whisperbrief.summarizer import prompts
from whisperbrief.summarizer.facts import FactsSidecar
from whisperbrief.summarizer.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


@dataclass
class Segment:
    t_start: float
    t_end: float
    chunks: list[Chunk]


@dataclass
class SegmentSummary:
    t_start: float
    t_end: float
    markdown: str


def _format_chunks(chunks: list[Chunk]) -> str:
    lines = []
    for c in chunks:
        ts = f"[{int(c.t_start // 60):02d}:{int(c.t_start % 60):02d}]"
        lines.append(f"{ts} {c.text}")
    return "\n".join(lines)


def _format_timerange(t_start: float, t_end: float) -> str:
    def fmt(t: float) -> str:
        return f"{int(t // 60):02d}:{int(t % 60):02d}"
    return f"{fmt(t_start)}–{fmt(t_end)}"


def chunk_segments(
    chunks: list[Chunk],
    segment_seconds: float,
    overlap_seconds: float,
) -> list[Segment]:
    """Slice chunks into overlapping segments by t_start.

    Boundary chunks may appear in two adjacent segments; the reducer relies on
    the facts sidecar (already deduped) for canonical Decisions/Actions and
    only uses segment narratives for the timeline / detailed-narrative sections.
    """
    if not chunks:
        return []
    total_end = max(c.t_end for c in chunks)
    segments: list[Segment] = []
    t = 0.0
    while t < total_end:
        seg_end = min(t + segment_seconds, total_end)
        seg_chunks = [
            c for c in chunks
            if c.t_start < seg_end and c.t_end > t
        ]
        if seg_chunks:
            segments.append(Segment(t_start=t, t_end=seg_end, chunks=seg_chunks))
        if seg_end >= total_end:
            break
        t = seg_end - overlap_seconds
        if t <= (segments[-1].t_start if segments else 0):
            t = seg_end  # safety: forward progress
    return segments


def summarize_segment(
    cfg: Config,
    ollama: OllamaClient,
    seg: Segment,
) -> SegmentSummary:
    user = prompts.SEGMENT_USER_TEMPLATE.format(
        t_start=_format_timerange(seg.t_start, seg.t_start),
        t_end=_format_timerange(seg.t_end, seg.t_end),
        transcript=_format_chunks(seg.chunks),
    )
    md = ollama.chat(
        model=cfg.llm.final_model,
        system=prompts.SEGMENT_SYSTEM,
        user=user,
        options={"temperature": 0.2},
    )
    return SegmentSummary(t_start=seg.t_start, t_end=seg.t_end, markdown=md)


def reduce_segments(
    cfg: Config,
    ollama: OllamaClient,
    segments: list[SegmentSummary],
    facts: FactsSidecar,
    *,
    title: str,
    when: datetime,
) -> str:
    seg_md = "\n\n".join(
        f"### Segment {i + 1} [{_format_timerange(s.t_start, s.t_end)}]\n{s.markdown}"
        for i, s in enumerate(segments)
    )
    system = prompts.REDUCE_SYSTEM.format(
        title=title or "Meeting summary",
        date=when.strftime("%Y-%m-%d"),
    )
    user = prompts.REDUCE_USER_TEMPLATE.format(
        facts_md=facts.render_md() or "(none)",
        segments=seg_md,
    )
    return ollama.chat(
        model=cfg.llm.final_model,
        system=system,
        user=user,
        options={"temperature": 0.2},
    )


def build_final_markdown(
    cfg: Config,
    ollama: OllamaClient,
    chunks: list[Chunk],
    facts: FactsSidecar,
    *,
    title: str,
    when: datetime,
) -> str:
    """Top-level: choose single-pass or map-reduce based on duration."""
    duration = chunks[-1].t_end if chunks else 0.0
    if duration <= cfg.summarizer.long_meeting_threshold_seconds:
        return _single_pass(cfg, ollama, chunks, facts, title=title, when=when)
    segments = chunk_segments(
        chunks,
        cfg.summarizer.segment_seconds,
        cfg.summarizer.segment_overlap_seconds,
    )
    seg_summaries = [summarize_segment(cfg, ollama, s) for s in segments]
    return reduce_segments(cfg, ollama, seg_summaries, facts, title=title, when=when)


def _single_pass(
    cfg: Config,
    ollama: OllamaClient,
    chunks: list[Chunk],
    facts: FactsSidecar,
    *,
    title: str,
    when: datetime,
) -> str:
    system = prompts.FINAL_SYSTEM.format(
        title=title or "Meeting summary",
        date=when.strftime("%Y-%m-%d"),
    )
    user = prompts.FINAL_USER_TEMPLATE.format(
        facts_md=facts.render_md() or "(none)",
        full_transcript=_format_chunks(chunks),
    )
    return ollama.chat(
        model=cfg.llm.final_model,
        system=system,
        user=user,
        options={"temperature": 0.2},
    )


def fallback_facts_only_markdown(
    facts: FactsSidecar,
    chunks: list[Chunk],
    *,
    title: str,
    when: datetime,
) -> str:
    """Emergency fallback when Ollama is unreachable at the end of the meeting."""
    duration = chunks[-1].t_end if chunks else 0.0
    parts: list[str] = [
        f"# {title or 'Meeting summary'} — {when.strftime('%Y-%m-%d')}",
        "",
        f"_LLM was unreachable at finalization; this summary contains only the "
        f"facts extracted live during the meeting (duration: {int(duration // 60)} min)._",
        "",
        "## Decisions",
        "\n".join(f"- {d}" for d in facts.decisions) or "_None recorded_",
        "",
        "## Action items",
        facts.render_action_items_table(),
        "",
        "## Open questions",
        "\n".join(f"- {q}" for q in facts.open_questions) or "_None recorded_",
        "",
        "## Key numbers",
        "\n".join(f"- {n}" for n in facts.key_numbers) or "_None recorded_",
        "",
    ]
    return "\n".join(parts)
