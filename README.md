# Local-AI-Dash

Local-AI-Dash is a Linux hardware monitor, OpenAI compatible model router, and desktop dashboard for running local LLMs. It is built as a 3 crate Rust 2024 workspace with `#![forbid(unsafe_code)]` across the workspace crates.

## Overview

The daemon runs on port `11435` by default and exposes an OpenAI compatible HTTP API alongside live telemetry endpoints. It routes requests to local Unsloth Studio, Strata, and Ollama backends with exact and folder prefix matching so short names never collide with longer ones (for example, `ling` never routes to `inkling`). Streaming responses pass through Server Sent Events without buffering.

Hardware metrics are read directly from Linux kernel interfaces (`/proc`, `/sys`, and `hwmon`), plus optional ZFS ARC stats when ZFS is present. There is no subprocess polling of `journalctl`, `ps`, or `ss`. Samples and benchmark results are stored in a SQLite WAL database with configurable retention and rollups. When running under systemd, the daemon holds a D-Bus `login1` wake lock inhibitor according to the configured policy (`always`, `on-inference`, or `off`). On laptops the default is `on-inference`; on desktops and servers the default is `always`.

The desktop GUI (`local-ai-dash`) renders an Apple Dark Mode Liquid Glass interface using `rust-glass 0.4.0`. It connects to the local daemon over HTTP and WebSocket and supports switching between the local machine and configured remote nodes.

## Architecture

| Crate | Binary | Responsibility |
| :--- | :--- | :--- |
| `local-ai-core` | Library | Shared API types, TOML and env config loader, memory fit evaluation, model registry, SQLite WAL store, and Linux `/proc`, `/sys`, `hwmon`, and ZFS ARC telemetry collectors. |
| `local-ai-daemon` | `local-ai-daemon` | Axum HTTP and WebSocket server on `:11435`, OpenAI compatible router with SSE streaming, backend health probing, benchmark runner, and D-Bus `login1` wake lock manager. |
| `local-ai-gui` | `local-ai-dash` | Desktop dashboard built with `rust-glass 0.4.0`, live charts, node switcher for local and remote daemons, and settings controls. |

## Build and Install

Requires Rust 1.90 or newer (edition 2024). Build the release workspace:

```bash
cargo build --release --workspace
```

Install both binaries into `~/.local/bin`:

```bash
install -Dm755 target/release/local-ai-daemon ~/.local/bin/local-ai-daemon
install -Dm755 target/release/local-ai-dash ~/.local/bin/local-ai-dash
```

Install and start the `systemd --user` unit:

```bash
install -Dm644 contrib/local-ai-daemon.service ~/.config/systemd/user/local-ai-daemon.service
systemctl --user daemon-reload
systemctl --user enable --now local-ai-daemon.service
```

To override bind settings or the wake lock mode without editing the installed unit file, run `systemctl --user edit local-ai-daemon` and add a `[Service]` block with `Environment=` entries. See the comments in [contrib/local-ai-daemon.service](contrib/local-ai-daemon.service).

Install the desktop launcher entry:

```bash
install -Dm644 contrib/local-ai-dash.desktop ~/.local/share/applications/local-ai-dash.desktop
```

Make sure `~/.local/bin` is on your session `PATH` so the desktop entry can launch `local-ai-dash`.

## Configuration

The daemon reads `~/.config/local-ai-dash/config.toml` if present and falls back to defaults otherwise. Environment variables override values loaded from the file.

Example `~/.config/local-ai-dash/config.toml`:

```toml
host = "0.0.0.0"
port = 11435
models_dir = "/path/to/models"
hermes_env_path = "/home/you/.hermes/.env"
wake_lock = "on-inference"

[backends]
unsloth_url = "http://127.0.0.1:8888"
llama_server_url = "http://127.0.0.1:8080"
strata_url = "http://127.0.0.1:11436"
ollama_url = "http://127.0.0.1:11434"

[storage]
db_path = "/home/you/.local/share/local-ai-dash/telemetry_history.sqlite3"
benchmarks_path = "/home/you/.local/share/local-ai-dash/model_benchmarks.json"
raw_retention_days = 7
rollup_retention_days = 365

[ui]
accent_preset = "apple-blue"
reduce_transparency = false
reduce_motion = false
glass_tint = 0.35

[[remote_nodes]]
name = "GPU Box"
url = "http://100.64.0.10:11435"
```

### Environment Variables

| Variable | Description | Default |
| :--- | :--- | :--- |
| `LOCAL_AI_HOST` | Bind host for the HTTP server. | `0.0.0.0` |
| `LOCAL_AI_PORT` | Bind port, valid range `1` to `65535`. | `11435` |
| `UNSLOTH_URL` | Base URL for the Unsloth Studio backend. | `http://127.0.0.1:8888` |
| `LLAMA_SERVER_URL` | Base URL for the llama.cpp `llama-server` backend. | `http://127.0.0.1:8080` |
| `STRATA_URL` | Base URL for the Strata backend. | `http://127.0.0.1:11436` |
| `OLLAMA_URL` | Base URL for the Ollama backend. | `http://127.0.0.1:11434` |
| `MODELS_DIR` | Directory scanned for local model folders. | Unset |
| `LOCAL_AI_DB_PATH` | Path to the SQLite WAL telemetry database. | `~/.local/share/local-ai-dash/telemetry_history.sqlite3` |
| `LOCAL_AI_BENCHMARKS_PATH` | Path to the saved benchmarks JSON file. | `~/.local/share/local-ai-dash/model_benchmarks.json` |
| `LOCAL_AI_HERMES_ENV` | Fallback env file path used for secret lookup. | `~/.hermes/.env` |
| `LOCAL_AI_WAKE_LOCK` | Wake lock mode: `always`, `on-inference`, or `off`. | `on-inference` on laptops, `always` otherwise |
| `UNSLOTH_STUDIO_API_KEY` | Optional API key for Unsloth Studio, read from the process environment first and then from `hermes_env_path`. | Unset |

`UNSLOTH_STUDIO_API_KEY` is wrapped in a redacted `SecretString` type that prevents serialization and excludes the value from `Debug` and `Display` output. Do not place API keys inside `config.toml`. Prompts, completions, authorization headers, and API keys are never logged.

## HTTP and WebSocket API

| Endpoint | Method / Protocol | Purpose |
| :--- | :--- | :--- |
| `/health` | `GET` | Daemon status, configured backend health, and alias count. |
| `/v1/models` | `GET` | OpenAI compatible list of discovered models, backend health, and real loaded residency. |
| `/v1/chat/completions` | `POST` | OpenAI compatible chat completions proxy with unbuffered SSE streaming. |
| `/api/v1/snapshot` | `GET` | Current host profile, hardware telemetry, memory headroom, wake lock state, active slots, and model list. |
| `/api/v1/history` | `GET` | Historical time series buckets from the SQLite WAL store. |
| `/api/v1/benchmarks` | `GET` | Stored model benchmark records. |
| `/api/v1/stream` | `WebSocket` | Live event stream for snapshots, token peek events, benchmark progress, and alerts. |

## License

**MIT + NO CLAUDE License (`MITNC-1.0`)**, `Copyright (c) 2026 Mario Marku`.

See [LICENSE](LICENSE) for the full text, including the Section 2 exclusion terms.
