"""Output path / filename rules (spec §7.6)."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(title: str) -> str:
    s = _SLUG_RE.sub("-", title.lower()).strip("-")
    return s or "untitled"


def render_filename(template: str, *, title: str, when: datetime | None = None) -> str:
    when = when or datetime.now()
    return template.format(
        date=when.strftime("%Y-%m-%d"),
        time=when.strftime("%H%M"),
        title_slug=slugify(title),
    )


def output_path(vault_path: Path, template: str, *, title: str, when: datetime | None = None) -> Path:
    return vault_path / render_filename(template, title=title, when=when)
