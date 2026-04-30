"""Append-only facts sidecar.

Holds Decisions, Action Items, Open Questions, Key Numbers extracted live
from each batch of new chunks. Deduped by normalized-string hash. The
sidecar fights anchor drift: the prose anchor may be rewritten freely,
but these facts are append-only and surfaced verbatim in the final doc.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Iterable

_WS_RE = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS_RE.sub(" ", s.lower().strip().rstrip(".!?,:;"))


def _hash(s: str) -> str:
    return hashlib.sha1(_norm(s).encode("utf-8")).hexdigest()[:16]


@dataclass
class ActionItem:
    owner: str
    task: str
    due: str = ""

    @property
    def hash_key(self) -> str:
        # Dedup by (owner, first 8 stemmed words of task).
        words = _norm(self.task).split()[:8]
        return _hash((_norm(self.owner) or "_") + "::" + " ".join(words))


@dataclass
class FactsSidecar:
    decisions: list[str] = field(default_factory=list)
    action_items: list[ActionItem] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    key_numbers: list[str] = field(default_factory=list)
    _seen_hashes: set[str] = field(default_factory=set)

    def merge_decisions(self, items: Iterable[str]) -> int:
        added = 0
        for item in items:
            if not item or not item.strip():
                continue
            h = "d:" + _hash(item)
            if h in self._seen_hashes:
                continue
            self._seen_hashes.add(h)
            self.decisions.append(item.strip())
            added += 1
        return added

    def merge_action_items(self, items: Iterable[ActionItem]) -> int:
        added = 0
        for item in items:
            if not item.task or not item.task.strip():
                continue
            h = "a:" + item.hash_key
            if h in self._seen_hashes:
                # Update due if newer one provided.
                if item.due:
                    for existing in self.action_items:
                        if existing.hash_key == item.hash_key and not existing.due:
                            existing.due = item.due
                continue
            self._seen_hashes.add(h)
            self.action_items.append(item)
            added += 1
        return added

    def merge_open_questions(self, items: Iterable[str]) -> int:
        added = 0
        for item in items:
            if not item or not item.strip():
                continue
            h = "q:" + _hash(item)
            if h in self._seen_hashes:
                continue
            self._seen_hashes.add(h)
            self.open_questions.append(item.strip())
            added += 1
        return added

    def merge_key_numbers(self, items: Iterable[str]) -> int:
        added = 0
        for item in items:
            if not item or not item.strip():
                continue
            h = "n:" + _hash(item)
            if h in self._seen_hashes:
                continue
            self._seen_hashes.add(h)
            self.key_numbers.append(item.strip())
            added += 1
        return added

    def render_md(self) -> str:
        parts: list[str] = []
        if self.decisions:
            parts.append("**Decisions**")
            parts.extend(f"- {d}" for d in self.decisions)
        if self.action_items:
            parts.append("**Action items**")
            for a in self.action_items:
                owner = a.owner or "—"
                due = f" (due {a.due})" if a.due else ""
                parts.append(f"- {owner}: {a.task}{due}")
        if self.open_questions:
            parts.append("**Open questions**")
            parts.extend(f"- {q}" for q in self.open_questions)
        if self.key_numbers:
            parts.append("**Key numbers**")
            parts.extend(f"- {n}" for n in self.key_numbers)
        return "\n".join(parts)

    def render_action_items_table(self) -> str:
        if not self.action_items:
            return "_None recorded_"
        rows = ["| Owner | Action | Due |", "|---|---|---|"]
        for a in self.action_items:
            owner = a.owner or "—"
            due = a.due or "—"
            task = a.task.replace("|", "\\|")
            rows.append(f"| {owner} | {task} | {due} |")
        return "\n".join(rows)

    def clear(self) -> None:
        self.decisions.clear()
        self.action_items.clear()
        self.open_questions.clear()
        self.key_numbers.clear()
        self._seen_hashes.clear()


def parse_facts_json(raw: str) -> tuple[list[str], list[ActionItem], list[str], list[str]]:
    """Parse the JSON output of the FACTS prompt. Tolerant of code fences and prose."""
    text = raw.strip()
    # Strip markdown code fences if the model added them despite instructions.
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    # Find the first {...} blob if there's surrounding prose.
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        text = m.group(0)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [], [], [], []
    decisions = [str(x) for x in (data.get("decisions") or []) if x]
    actions_raw = data.get("action_items") or []
    actions: list[ActionItem] = []
    for a in actions_raw:
        if not isinstance(a, dict):
            continue
        actions.append(
            ActionItem(
                owner=str(a.get("owner", "") or "").strip(),
                task=str(a.get("task", "") or "").strip(),
                due=str(a.get("due", "") or "").strip(),
            )
        )
    questions = [str(x) for x in (data.get("open_questions") or []) if x]
    numbers = [str(x) for x in (data.get("key_numbers") or []) if x]
    return decisions, actions, questions, numbers
