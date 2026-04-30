"""CLI entrypoint with rich.live UI.

Usage:
    whisperbrief start [--title TEXT] [--config PATH]
    whisperbrief verify-config

On start: activates io_guard sandbox, starts audio capture + STT supervisor +
rolling summarizer, opens a rich.live pane. On Ctrl-C or `s`+Enter, stops the
pipeline, runs the final pass, writes the .md, wipes in-memory state.
"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from whisperbrief import io_guard
from whisperbrief.audio_capture import AudioCapture, AudioCaptureError
from whisperbrief.config import Config, load_config
from whisperbrief.paths import output_path
from whisperbrief.state import RollingState
from whisperbrief.stt import select_backend
from whisperbrief.summarizer import map_reduce
from whisperbrief.summarizer.facts import FactsSidecar
from whisperbrief.summarizer.ollama_client import OllamaClient, OllamaUnreachable
from whisperbrief.summarizer.rolling import RollingSummarizer
from whisperbrief.summary_writer import write_summary
from whisperbrief.supervisor import SttSupervisor

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="whisperbrief")
    p.add_argument("--config", type=Path, default=None, help="path to config.toml")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_start = sub.add_parser("start", help="Begin a recording session")
    sp_start.add_argument("--title", default="meeting")

    sub.add_parser("verify-config", help="Load config and print resolved values")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_parser().parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "verify-config":
        print(f"config loaded from: {cfg.source_path}")
        print(f"  vault_path: {cfg.output.vault_path}")
        print(f"  stt: backend={cfg.stt.backend} model={cfg.stt.model}")
        print(f"  llm: {cfg.llm.host} rolling={cfg.llm.rolling_model} final={cfg.llm.final_model}")
        return 0

    if args.cmd == "start":
        return run_session(cfg, title=args.title)

    return 2


def run_session(cfg: Config, *, title: str) -> int:
    console = Console()
    state = RollingState(recent_context_chunks=cfg.summarizer.recent_context_chunks)
    facts = FactsSidecar()

    # Activate the privacy sandbox BEFORE any audio/STT work.
    io_guard.activate(cfg.llm.host_tuple)

    # STT backend
    try:
        backend = select_backend(cfg.stt.backend)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        return 3

    # Audio capture
    audio = AudioCapture(
        sample_rate=cfg.audio.sample_rate,
        chunk_seconds=cfg.audio.chunk_seconds,
        device=cfg.audio.device,
    )
    audio.set_drop_callback(state.incr_dropped_audio)

    try:
        audio.start()
    except AudioCaptureError as e:
        console.print(f"[red]{e}[/red]")
        return 4

    # Summarizer
    ollama = OllamaClient(host=cfg.llm.host)
    if not ollama.ping():
        console.print(
            f"[yellow]warning: Ollama not reachable at {cfg.llm.host}. "
            "Run `ollama serve`. Continuing — will retry during session.[/yellow]"
        )

    supervisor = SttSupervisor(cfg, state, audio, backend)
    rolling = RollingSummarizer(cfg, state, facts, ollama)

    state.start()
    supervisor.start()
    rolling.start()

    stop_event = threading.Event()

    def _on_signal(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    console.print(f"[green]whisperbrief recording: '{title}'.[/green] Press Ctrl-C to stop.")

    # rich.live UI loop
    try:
        with Live(_render(state), console=console, refresh_per_second=4, screen=False) as live:
            while not stop_event.is_set():
                live.update(_render(state))
                time.sleep(0.25)
    except KeyboardInterrupt:
        pass

    console.print("[yellow]stopping capture; generating final summary…[/yellow]")
    audio.stop()
    supervisor.stop()
    rolling.stop()

    chunks = state.all_chunks_view()
    when = datetime.now()
    target = output_path(
        cfg.output.vault_path,
        cfg.output.filename_template,
        title=title,
        when=when,
    )

    final_md = _build_final(cfg, ollama, chunks, facts, title=title, when=when, console=console)

    try:
        written = write_summary(cfg.output.vault_path, target, final_md)
        console.print(f"[green]wrote summary:[/green] {written}")
    except Exception as e:
        console.print(f"[red]failed to write summary: {e}[/red]")
        console.print("[yellow]dumping markdown to stdout so you can copy it:[/yellow]")
        console.print("\n" + final_md)
        # Still wipe state.
        state.reset()
        facts.clear()
        ollama.close()
        return 5

    # Privacy: wipe all in-memory transcript / summary state.
    state.reset()
    facts.clear()
    ollama.close()

    return 0


def _build_final(
    cfg: Config,
    ollama: OllamaClient,
    chunks,
    facts: FactsSidecar,
    *,
    title: str,
    when: datetime,
    console: Console,
) -> str:
    if not chunks:
        return (
            f"# {title} — {when.strftime('%Y-%m-%d')}\n\n"
            "_No transcript was captured._\n"
        )
    try:
        return map_reduce.build_final_markdown(
            cfg, ollama, chunks, facts, title=title, when=when
        )
    except OllamaUnreachable:
        console.print("[yellow]Ollama unreachable; emitting facts-only fallback.[/yellow]")
        return map_reduce.fallback_facts_only_markdown(facts, chunks, title=title, when=when)
    except Exception as e:
        console.print(f"[red]final summarization failed: {e} — falling back to facts-only.[/red]")
        return map_reduce.fallback_facts_only_markdown(facts, chunks, title=title, when=when)


def _render(state: RollingState):
    snap = state.snapshot()
    status_color = {
        "RUNNING": "green",
        "OLLAMA_DOWN": "yellow",
        "STT_DEAD": "red",
        "STOPPING": "yellow",
        "STOPPED": "white",
        "IDLE": "white",
    }.get(snap["status"], "white")

    duration = int(snap["duration_s"])
    mm, ss = divmod(duration, 60)
    header = Text.assemble(
        ("whisperbrief ", "bold"),
        (f"[{snap['status']}] ", status_color),
        (f"{mm:02d}:{ss:02d} ", "cyan"),
        (f"chunks={snap['n_chunks']} dropped={snap['dropped_audio_frames']}", "dim"),
    )
    if snap["banner"]:
        header.append("  ")
        header.append(snap["banner"], style="yellow")

    facts_md = snap["facts_rendered_md"] or "_(no facts yet)_"
    anchor_md = snap["anchor_md"] or "_(summary will appear after first batch of chunks)_"

    return Group(
        Panel(header, title="status", border_style=status_color),
        Panel(Markdown(facts_md), title="facts (live, append-only)", border_style="blue"),
        Panel(Markdown(anchor_md), title="rolling summary", border_style="magenta"),
    )


if __name__ == "__main__":
    sys.exit(main())
