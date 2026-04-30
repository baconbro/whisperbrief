from __future__ import annotations

import socket
from pathlib import Path

import pytest

from whisperbrief import io_guard


def test_blocks_write_outside_vault(tmp_path: Path):
    io_guard.activate(("127.0.0.1", 11434))
    forbidden = tmp_path / "leaked.txt"
    with pytest.raises(io_guard.PrivacyViolation):
        with open(forbidden, "w") as f:
            f.write("nope")
    assert not forbidden.exists()


def test_allows_write_inside_unlocked_dir(tmp_path: Path):
    io_guard.activate(("127.0.0.1", 11434))
    target = tmp_path / "summary.md"
    with io_guard.unlock_for_write(tmp_path):
        with open(target, "w") as f:
            f.write("hello")
    assert target.read_text() == "hello"


def test_unlock_does_not_leak_after_block(tmp_path: Path):
    io_guard.activate(("127.0.0.1", 11434))
    target = tmp_path / "summary.md"
    with io_guard.unlock_for_write(tmp_path):
        target.write_text("ok")
    forbidden = tmp_path / "after.txt"
    with pytest.raises(io_guard.PrivacyViolation):
        forbidden.write_text("nope")


def test_blocks_non_localhost_connection():
    io_guard.activate(("127.0.0.1", 11434))
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.1)
    try:
        with pytest.raises(io_guard.PrivacyViolation):
            s.connect(("8.8.8.8", 80))
    finally:
        s.close()


def test_allows_localhost_connection_on_configured_port():
    """connect() to the configured port is permitted by the guard.

    We don't need a real server — we expect the connect to either succeed
    (if something's listening) or raise ConnectionRefusedError, but NOT
    PrivacyViolation.
    """
    io_guard.activate(("127.0.0.1", 11434))
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.1)
    try:
        try:
            s.connect(("127.0.0.1", 11434))
        except (ConnectionRefusedError, OSError):
            pass  # acceptable — guard didn't intervene
    finally:
        s.close()


def test_reads_are_unaffected(tmp_path: Path):
    payload = tmp_path / "input.txt"
    # write before guard is active
    payload.write_text("readable")
    io_guard.activate(("127.0.0.1", 11434))
    assert payload.read_text() == "readable"


def test_tempfile_is_blocked(tmp_path: Path):
    """tempfile.NamedTemporaryFile uses os.open with O_CREAT, which the guard
    catches via the os.open monkeypatch."""
    import tempfile  # noqa: I001 — testing the guard, not source code

    io_guard.activate(("127.0.0.1", 11434))
    with pytest.raises(io_guard.PrivacyViolation):
        # default dir is /tmp, not whitelisted
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as _:
            pass
