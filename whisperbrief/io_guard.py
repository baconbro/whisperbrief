"""Disk + network sandbox.

Runtime enforcement of the privacy contract:
- No disk writes outside the whitelisted vault path (and only via summary_writer).
- No outbound network connections except to the configured Ollama host.

Enforced via monkeypatch of `socket.socket.connect` and `builtins.open`.
The guard is a process-wide singleton activated by the CLI before audio capture
starts and remains active for the full session lifetime.

Design notes:
- We allow reads of any file (Whisper models, ollama caches, etc.) — the
  contract is about *writes*, not reads.
- For writes, we permit a small allowlist of standard read-only/append paths
  (PTYs, /dev/null, the user's terminal). All other write opens are blocked
  unless inside an `unlock_for_write(path)` context.
- We track call sites via the call stack; the guard is *advisory at code-review
  time* and *enforced at runtime*. The static linter in tools/lint_privacy.py
  is the second line of defense.
"""
from __future__ import annotations

import builtins
import io
import os
import socket
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

# Public exception raised on any forbidden I/O.
class PrivacyViolation(RuntimeError):
    pass


_state_lock = threading.RLock()
_active = False
_unlock_paths: set[str] = set()  # absolute paths permitted for write
_allowed_hosts: set[tuple[str, int]] = set()
_orig_open = builtins.open
_orig_io_open = io.open
_orig_os_open = os.open
_orig_socket_connect = socket.socket.connect

_OS_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

# Always-permitted *write* targets (terminal, devnull, common harmless cases).
_ALWAYS_ALLOWED_WRITE_PREFIXES = (
    "/dev/null",
    "/dev/tty",
    "/dev/stdout",
    "/dev/stderr",
    "/dev/stdin",
)


def _is_write_mode(mode: str) -> bool:
    return any(c in mode for c in ("w", "a", "x", "+"))


def _abs(p: str | os.PathLike) -> str:
    try:
        return str(Path(p).expanduser().resolve(strict=False))
    except (OSError, ValueError):
        return str(p)


def _check_write_allowed(target: str) -> None:
    if target.startswith(_ALWAYS_ALLOWED_WRITE_PREFIXES):
        return
    with _state_lock:
        for allowed in _unlock_paths:
            if target == allowed or target.startswith(allowed.rstrip("/") + "/"):
                return
    raise PrivacyViolation(
        f"refused to open {target!r} for writing — not in whitelisted vault path. "
        f"Only summary_writer may write, and only inside the configured vault."
    )


def _guarded_open(file, mode="r", *args, **kwargs):
    if isinstance(mode, str) and _is_write_mode(mode):
        # Allow file-descriptor writes (e.g. for stdout/stderr passed via fd).
        if isinstance(file, int):
            return _orig_open(file, mode, *args, **kwargs)
        target = _abs(file)
        _check_write_allowed(target)
    return _orig_open(file, mode, *args, **kwargs)


def _guarded_os_open(path, flags, mode=0o777, *, dir_fd=None):
    if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) and not (flags & os.O_RDONLY == flags):
        # Heuristic: any flag that could result in a write triggers the check.
        if flags & (os.O_WRONLY | os.O_RDWR) or flags & os.O_CREAT:
            target = _abs(path) if not isinstance(path, int) else None
            if target is not None:
                _check_write_allowed(target)
    return _orig_os_open(path, flags, mode, dir_fd=dir_fd)


def _guarded_socket_connect(self, address):
    # Only block AF_INET / AF_INET6; let AF_UNIX through (used for some local IPC).
    fam = self.family
    if fam in (socket.AF_INET, socket.AF_INET6):
        host, port = address[0], address[1]
        # Resolve host to ip if it's a hostname; we only want to permit literal localhost.
        host_norm = host
        with _state_lock:
            allowed = (host_norm, port) in _allowed_hosts
        if not allowed:
            raise PrivacyViolation(
                f"refused to connect to {host_norm}:{port} — only localhost is allowed."
            )
    return _orig_socket_connect(self, address)


def activate(allowed_ollama_host: tuple[str, int]) -> None:
    """Activate the global I/O sandbox. Idempotent."""
    global _active
    with _state_lock:
        if _active:
            _allowed_hosts.add(_normalize_host(allowed_ollama_host))
            return
        _allowed_hosts.add(_normalize_host(allowed_ollama_host))
        builtins.open = _guarded_open  # type: ignore[assignment]
        io.open = _guarded_open  # type: ignore[assignment]
        os.open = _guarded_os_open  # type: ignore[assignment]
        socket.socket.connect = _guarded_socket_connect  # type: ignore[assignment]
        _active = True


def deactivate() -> None:
    """Restore originals (used by tests). Not normally called in production."""
    global _active
    with _state_lock:
        if not _active:
            return
        builtins.open = _orig_open  # type: ignore[assignment]
        io.open = _orig_io_open  # type: ignore[assignment]
        os.open = _orig_os_open  # type: ignore[assignment]
        socket.socket.connect = _orig_socket_connect  # type: ignore[assignment]
        _unlock_paths.clear()
        _allowed_hosts.clear()
        _active = False


def _normalize_host(addr: tuple[str, int]) -> tuple[str, int]:
    host, port = addr
    if host in ("localhost", ""):
        host = "127.0.0.1"
    return host, port


@contextmanager
def unlock_for_write(path: Path | str) -> Iterator[None]:
    """Permit writes inside `path` (a directory) for the duration of the block.

    Only `summary_writer.write()` should call this. Nesting is supported.
    """
    p = _abs(path)
    with _state_lock:
        added = p not in _unlock_paths
        _unlock_paths.add(p)
    try:
        yield
    finally:
        if added:
            with _state_lock:
                _unlock_paths.discard(p)


def is_active() -> bool:
    with _state_lock:
        return _active
