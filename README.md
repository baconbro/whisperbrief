# whisperbrief

A local, push-to-record CLI tool that listens to a meeting, builds a structured markdown summary in real time, and writes only the summary to disk — **no audio, no transcript, ever persisted**.

## Privacy contract

- No audio file ever on disk. PCM lives in `numpy` arrays in RAM only.
- No transcript file ever on disk. Chunk text is held in RAM, wiped on stop.
- No outbound network beyond `127.0.0.1:11434` (Ollama).
- The only artifact written is the final summary `.md` at the configured path.

These properties are enforced at runtime by `whisperbrief.io_guard` and tested in `tests/test_privacy.py`.

## Install

Apple Silicon Mac:
```
make install-mac
```

Linux / Intel Mac (development):
```
make install-linux
```

This pulls the appropriate STT backend (`mlx-whisper` on Apple Silicon, `faster-whisper` elsewhere). The backend is auto-detected at runtime; override via `[stt] backend` in the config file.

You also need [Ollama](https://ollama.ai) running locally with the model you configured (default `gemma3:12b`).

## Run

```
whisperbrief start --title "weekly sync"
```

A live preview pane shows the running summary. Press Ctrl-C or `s`+Enter to stop. The tool writes the final `.md` and prints its path.

Config lives at `~/.config/whisperbrief/config.toml` (auto-created on first run with defaults from `config.toml.example`).

## Verify privacy

```
make verify-privacy
```

Runs the static lint check (`tools/lint_privacy.py`) and the runtime test suite (`tests/test_privacy.py`), which:

1. Snapshots the filesystem before/after a synthetic-PCM session and asserts only the configured summary `.md` is created.
2. Monkeypatches `socket.socket.connect` and asserts every connect target is `127.0.0.1`/`::1` only.
3. Verifies in-memory state is wiped after stop.

For an end-to-end real-meeting check on macOS:
```
lsof -p <pid>     # during the session, no FDs to audio/transcript files
nettop -p <pid>   # only localhost:11434 traffic
```

## Architecture

See `whisperbrief/` modules — one module per spec section. Threading: audio callback → bounded PCM queue → STT worker → chunk queue → summarizer worker (chunk-count-driven, K=2) → `RollingState` → `rich.live` UI.

The rolling summary uses an **iterative-anchor** algorithm: a single anchor markdown is rewritten each cycle from `(previous anchor + recent chunks + append-only facts sidecar)`. The facts sidecar (decisions, action items, open questions, key numbers) is append-only and dedup'd by hash, which prevents anchor drift across long sessions.

For meetings >1h, the final pass is a 20-min map-reduce with 2-min overlap and explicit dedup tagging.

## Out of scope

This is **not** a recorder and **not** a transcription tool. There is no "export audio" or "export transcript" feature, and there never will be — those features would violate the privacy contract that justifies this tool's existence.
