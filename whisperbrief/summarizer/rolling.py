"""Iterative-anchor rolling summarizer.

Each iteration (every K_NEW new chunks):
1. Facts extraction (cheap LLM call) on `pending` chunks only — append to sidecar.
2. Anchor rewrite (main LLM call) using current anchor + recent_chunks (overlap)
   + new pending + rendered facts. Overlap is what fights drift.
3. Slide window: pending -> recent_chunks (FIFO).
4. Every N iterations, run a consolidation pass with no chunk text — structural
   cleanup of the anchor from the facts sidecar alone.
"""
from __future__ import annotations

import logging
import threading
import time

from whisperbrief.config import Config
from whisperbrief.state import Chunk, RollingState
from whisperbrief.summarizer import prompts
from whisperbrief.summarizer.facts import FactsSidecar, parse_facts_json
from whisperbrief.summarizer.ollama_client import OllamaClient, OllamaError, OllamaUnreachable

logger = logging.getLogger(__name__)


def _format_chunks(chunks: list[Chunk]) -> str:
    if not chunks:
        return "(none)"
    lines = []
    for c in chunks:
        ts = f"[{int(c.t_start // 60):02d}:{int(c.t_start % 60):02d}]"
        lines.append(f"{ts} {c.text}")
    return "\n".join(lines)


class RollingSummarizer:
    def __init__(
        self,
        cfg: Config,
        state: RollingState,
        facts: FactsSidecar,
        ollama: OllamaClient,
    ) -> None:
        self.cfg = cfg
        self.state = state
        self.facts = facts
        self.ollama = ollama
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ollama_first_failure_at: float | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="rolling-summarizer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        cadence = self.cfg.summarizer.chunks_per_anchor_update
        idle_timeout = 120.0
        consolidate_every = self.cfg.summarizer.consolidation_every_n_iters
        last_attempt = time.monotonic()

        while not self._stop.is_set():
            time.sleep(0.5)
            snap = self.state.snapshot()
            pending_count = len(self.state.pending)
            now = time.monotonic()
            should_update = (
                pending_count >= cadence
                or (pending_count > 0 and (now - last_attempt) >= idle_timeout)
            )
            if not should_update:
                continue

            new_chunks = self.state.take_pending()
            if not new_chunks:
                continue
            last_attempt = now

            try:
                self._update_facts(new_chunks)
                self._update_anchor(new_chunks)
                if (
                    self.state.iter_count > 0
                    and self.state.iter_count % consolidate_every == 0
                ):
                    self._consolidate()
                self._ollama_first_failure_at = None
                if self.state.status == "OLLAMA_DOWN":
                    self.state.set_status("RUNNING", banner="")
            except OllamaUnreachable as e:
                self._mark_ollama_down(e)
            except OllamaError as e:
                logger.warning("ollama error: %s", e)
                self.state.set_status("RUNNING", banner=f"LLM error: {e}")

    def _update_facts(self, new_chunks: list[Chunk]) -> None:
        raw = self.ollama.chat(
            model=self.cfg.llm.rolling_model,
            system=prompts.FACTS_SYSTEM,
            user=prompts.FACTS_USER_TEMPLATE.format(new_chunks=_format_chunks(new_chunks)),
            options={"temperature": 0.0},
        )
        decisions, actions, questions, numbers = parse_facts_json(raw)
        self.facts.merge_decisions(decisions)
        self.facts.merge_action_items(actions)
        self.facts.merge_open_questions(questions)
        self.facts.merge_key_numbers(numbers)

    def _update_anchor(self, new_chunks: list[Chunk]) -> None:
        recent = self.state.recent_view()
        # recent already contains new_chunks after add_chunk; show "older context" only.
        new_seqs = {c.seq for c in new_chunks}
        older_recent = [c for c in recent if c.seq not in new_seqs]

        user = prompts.ROLLING_USER_TEMPLATE.format(
            current_summary=self.state.anchor_md or "(empty — first update)",
            facts_md=self.facts.render_md() or "(none yet)",
            recent_chunks=_format_chunks(older_recent),
            new_chunks=_format_chunks(new_chunks),
        )
        anchor_md = self.ollama.chat(
            model=self.cfg.llm.rolling_model,
            system=prompts.ROLLING_SYSTEM,
            user=user,
            options={"temperature": 0.2},
        )
        self.state.update_anchor(anchor_md=anchor_md, facts_rendered_md=self.facts.render_md())

    def _consolidate(self) -> None:
        user = prompts.ROLLING_USER_TEMPLATE.format(
            current_summary=self.state.anchor_md,
            facts_md=self.facts.render_md() or "(none)",
            recent_chunks="(consolidation pass — no chunks)",
            new_chunks="(consolidation pass — restructure the current summary "
                       "to be tight and well-organized; do not add content)",
        )
        anchor_md = self.ollama.chat(
            model=self.cfg.llm.rolling_model,
            system=prompts.ROLLING_SYSTEM,
            user=user,
            options={"temperature": 0.1},
        )
        self.state.update_anchor(anchor_md=anchor_md, facts_rendered_md=self.facts.render_md())

    def _mark_ollama_down(self, err: Exception) -> None:
        if self._ollama_first_failure_at is None:
            self._ollama_first_failure_at = time.monotonic()
        elapsed = time.monotonic() - self._ollama_first_failure_at
        grace = self.cfg.summarizer.ollama_down_grace_seconds
        if elapsed < grace:
            self.state.set_status("OLLAMA_DOWN", banner=f"LLM down ({int(elapsed)}s): retrying")
        else:
            self.state.set_status(
                "OLLAMA_DOWN",
                banner=f"LLM down >{int(grace)}s: facts-only fallback active",
            )
        logger.warning("ollama unreachable: %s", err)
