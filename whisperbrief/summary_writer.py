"""The ONLY module allowed to write to disk.

Writes the final markdown summary atomically (temp file + rename) inside the
configured vault path. Activates an `io_guard.unlock_for_write` window for the
vault directory only, so any other write attempt during finalization still
raises `PrivacyViolation`.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from whisperbrief import io_guard

logger = logging.getLogger(__name__)


class WriteError(RuntimeError):
    pass


def write_summary(
    vault_path: Path,
    target_path: Path,
    markdown: str,
) -> Path:
    """Atomically write `markdown` to `target_path` inside `vault_path`.

    Returns the resolved final path. Raises WriteError on failure.
    """
    vault = vault_path.expanduser().resolve()
    target = target_path.expanduser().resolve()
    if vault not in target.parents and vault != target.parent:
        raise WriteError(f"target {target} is not inside vault {vault}")

    try:
        vault.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise WriteError(f"cannot create vault directory {vault}: {e}") from e

    tmp_path = target.with_suffix(target.suffix + ".tmp")

    with io_guard.unlock_for_write(vault):
        try:
            # Atomic write: open temp, write, fsync, rename.
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(markdown if markdown.endswith("\n") else markdown + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target)
        except OSError as e:
            # Best-effort cleanup of tmp file.
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise WriteError(f"failed writing {target}: {e}") from e

    logger.info("wrote summary to %s", target)
    return target
