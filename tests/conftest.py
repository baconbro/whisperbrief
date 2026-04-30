"""Shared test fixtures."""
from __future__ import annotations

from pathlib import Path

import pytest

from whisperbrief import io_guard


@pytest.fixture(autouse=True)
def _deactivate_io_guard_after_test():
    """Ensure the global io_guard is deactivated between tests.

    Tests may activate it explicitly; deactivate at teardown so a failing
    test doesn't break subsequent ones (or pytest's own bookkeeping).
    """
    yield
    if io_guard.is_active():
        io_guard.deactivate()


@pytest.fixture
def tmp_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    vault.mkdir()
    return vault
