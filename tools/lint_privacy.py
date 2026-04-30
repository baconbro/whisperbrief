"""Static privacy lint.

Greps the source tree for forbidden constructs that could violate the privacy
contract. Run via `make verify-privacy` or directly:

    python tools/lint_privacy.py

Exits non-zero on any violation. Intended as a cheap second line of defense
behind the runtime io_guard and the snapshot-diff test.

Rules:
- `tempfile` / `NamedTemporaryFile` / `mkstemp` / `mkdtemp` may not appear
  in any production module. Tests are exempt.
- The strings `.wav`, `.mp3`, `.flac`, `.ogg` may not appear (we never produce
  audio files of any kind).
- `open(...)` in write/append mode may only appear in `summary_writer.py`.
- Networking: `http://` / `https://` URLs that are NOT localhost may not appear
  in production source (configurable Ollama host is fine, it's normalized).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "whisperbrief"
ALLOWED_WRITE_MODULE = SRC / "summary_writer.py"

FORBIDDEN_TEMPFILE = re.compile(
    r"\b(tempfile|NamedTemporaryFile|mkstemp|mkdtemp|TemporaryDirectory)\b"
)
FORBIDDEN_AUDIO_EXT = re.compile(r"\.(wav|mp3|flac|ogg|m4a|aac)\b", re.IGNORECASE)
WRITE_OPEN = re.compile(
    r"""open\s*\(\s*[^,]+,\s*['"][^'"]*[wax+][^'"]*['"]"""
)
NON_LOCAL_URL = re.compile(
    r"""https?://(?!(localhost|127\.0\.0\.1|::1)(?::\d+)?[/'"\s])[^\s'"]+"""
)

violations: list[str] = []


def _strip_docstrings(text: str) -> str:
    """Replace lines inside triple-quoted strings with blank lines so the line
    numbers in violations stay accurate but matches inside docstrings/strings
    don't trigger false positives."""
    out: list[str] = []
    in_block = False
    delim = ""
    for line in text.splitlines():
        if not in_block:
            # Look for a triple-quote that opens a block on this line.
            for d in ('"""', "'''"):
                idx = line.find(d)
                if idx == -1:
                    continue
                # Does it close on the same line?
                rest = line[idx + 3:]
                if d in rest:
                    # Single-line triple-quoted; blank that whole line for matching.
                    out.append("")
                    break
                in_block = True
                delim = d
                # Keep code BEFORE the opening triple quote so e.g.
                # `x = """...` still has `x = ` checked. Replace from the quote on.
                out.append(line[:idx])
                break
            else:
                out.append(line)
        else:
            if delim in line:
                in_block = False
                # Skip this closing line entirely.
                out.append("")
            else:
                out.append("")
    return "\n".join(out)


def scan(path: Path) -> None:
    raw = path.read_text(encoding="utf-8", errors="replace")
    text = _strip_docstrings(raw)
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if FORBIDDEN_TEMPFILE.search(line):
            violations.append(f"{path}:{lineno}: tempfile machinery is forbidden: {stripped}")
        if FORBIDDEN_AUDIO_EXT.search(line):
            violations.append(f"{path}:{lineno}: audio file extension reference: {stripped}")

        if WRITE_OPEN.search(line) and path != ALLOWED_WRITE_MODULE:
            violations.append(
                f"{path}:{lineno}: write-mode open() outside summary_writer.py: {stripped}"
            )

        for m in NON_LOCAL_URL.finditer(line):
            url = m.group(0)
            violations.append(f"{path}:{lineno}: non-localhost URL: {url}")


def main() -> int:
    for py in SRC.rglob("*.py"):
        scan(py)
    if violations:
        print("Privacy lint failed:", file=sys.stderr)
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        return 1
    print(f"Privacy lint: OK ({sum(1 for _ in SRC.rglob('*.py'))} files scanned)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
