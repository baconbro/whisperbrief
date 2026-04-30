"""Configuration loader. Creates ~/.config/whisperbrief/config.toml on first run."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

CONFIG_DIR = Path("~/.config/whisperbrief").expanduser()
CONFIG_PATH = CONFIG_DIR / "config.toml"

DEFAULT_CONFIG_TOML = """\
[output]
vault_path = "~/Obsidian/Vault/Meetings"
filename_template = "{date}-{time}-{title_slug}.md"

[audio]
sample_rate = 16000
chunk_seconds = 30
device = "default"

[stt]
backend = "auto"
model = "large-v3-turbo"
compute_type = "auto"

[llm]
backend = "ollama"
host = "http://localhost:11434"
rolling_model = "gemma3:12b"
final_model = "gemma3:12b"

[ui]
mode = "cli"
hotkey = ""

[summarizer]
chunks_per_anchor_update = 2
recent_context_chunks = 6
consolidation_every_n_iters = 10
ollama_down_grace_seconds = 300
long_meeting_threshold_seconds = 3600
segment_seconds = 1200
segment_overlap_seconds = 120
"""


@dataclass(frozen=True)
class OutputCfg:
    vault_path: Path
    filename_template: str


@dataclass(frozen=True)
class AudioCfg:
    sample_rate: int
    chunk_seconds: float
    device: str


@dataclass(frozen=True)
class SttCfg:
    backend: str
    model: str
    compute_type: str


@dataclass(frozen=True)
class LlmCfg:
    backend: str
    host: str
    rolling_model: str
    final_model: str

    @property
    def host_tuple(self) -> tuple[str, int]:
        parsed = urlparse(self.host)
        return parsed.hostname or "127.0.0.1", parsed.port or 11434


@dataclass(frozen=True)
class UiCfg:
    mode: str
    hotkey: str


@dataclass(frozen=True)
class SummarizerCfg:
    chunks_per_anchor_update: int
    recent_context_chunks: int
    consolidation_every_n_iters: int
    ollama_down_grace_seconds: float
    long_meeting_threshold_seconds: float
    segment_seconds: float
    segment_overlap_seconds: float


@dataclass(frozen=True)
class Config:
    output: OutputCfg
    audio: AudioCfg
    stt: SttCfg
    llm: LlmCfg
    ui: UiCfg
    summarizer: SummarizerCfg
    source_path: Path | None = field(default=None)


def _ensure_default_config(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")


def _load_toml(path: Path) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def load_config(path: Path | None = None) -> Config:
    """Load config from `path` or `~/.config/whisperbrief/config.toml`.

    Auto-creates the file with sane defaults if missing (spec §13 Q4).
    """
    cfg_path = Path(path).expanduser() if path else CONFIG_PATH
    if path is None:
        _ensure_default_config(cfg_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"config not found: {cfg_path}")

    raw = _load_toml(cfg_path)
    defaults = tomllib.loads(DEFAULT_CONFIG_TOML)
    merged = _deep_merge(defaults, raw)

    out = merged["output"]
    aud = merged["audio"]
    stt = merged["stt"]
    llm = merged["llm"]
    ui = merged["ui"]
    sm = merged["summarizer"]

    vault = Path(os.path.expandvars(out["vault_path"])).expanduser()

    return Config(
        output=OutputCfg(vault_path=vault, filename_template=out["filename_template"]),
        audio=AudioCfg(
            sample_rate=int(aud["sample_rate"]),
            chunk_seconds=float(aud["chunk_seconds"]),
            device=str(aud["device"]),
        ),
        stt=SttCfg(backend=stt["backend"], model=stt["model"], compute_type=stt["compute_type"]),
        llm=LlmCfg(
            backend=llm["backend"],
            host=llm["host"],
            rolling_model=llm["rolling_model"],
            final_model=llm["final_model"],
        ),
        ui=UiCfg(mode=ui["mode"], hotkey=ui["hotkey"]),
        summarizer=SummarizerCfg(
            chunks_per_anchor_update=int(sm["chunks_per_anchor_update"]),
            recent_context_chunks=int(sm["recent_context_chunks"]),
            consolidation_every_n_iters=int(sm["consolidation_every_n_iters"]),
            ollama_down_grace_seconds=float(sm["ollama_down_grace_seconds"]),
            long_meeting_threshold_seconds=float(sm["long_meeting_threshold_seconds"]),
            segment_seconds=float(sm["segment_seconds"]),
            segment_overlap_seconds=float(sm["segment_overlap_seconds"]),
        ),
        source_path=cfg_path,
    )


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
