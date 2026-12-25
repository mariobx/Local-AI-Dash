<p align="center">
  <img src="assets/murmur-logo.png" alt="Murmur Logo" width="144" height="144" />
</p>

<h1 align="center">Murmur</h1>

<p align="center">
  <strong>Model-Agnostic AI Swarm Control Plane, Multi-Protocol Gateway, MCP Delegation Server &amp; Apple Dark Liquid Glass Visualizer</strong>
</p>

<p align="center">
  Connect <em>any</em> orchestrator (Antigravity, Claude Code, Claude Desktop, ChatGPT/Codex, Cursor, Gemini CLI, Kimi, or custom scripts) to <em>any</em> local GPU engine or cloud BYOK endpoint — and watch every live route, thought, subagent delegation, and hardware metric stream at 60 fps.
</p>

---

## Highlights

- **Zero-Config Local Engine Discovery (8 Runtimes):** Auto-probes **Ollama**, **LM Studio**, **llama.cpp Server**, **vLLM**, **SGLang**, **MLX LM Server**, **Unsloth Studio**, and **Strata Engine** on localhost, surfacing online models immediately and offering 1-click official install links for runtimes you have not installed yet.
- **15 BYOK Cloud Vendors + Custom Inference Links:** Built-in presets for **Nous Research**, **OpenRouter**, **Kimi**, **Moonshot**, **Anthropic Claude**, **Google Gemini**, **OpenAI**, **DeepSeek**, **Groq**, **xAI**, **Mistral**, **Together**, **Fireworks**, **Cerebras**, and **LiteLLM**, plus a **"+ Custom Endpoint"** form for any OpenAI-, Anthropic-, or Gemini-compatible URL.
- **Multi-Protocol Translation Gateway (`:11435`):**
  - OpenAI Chat Completions (`/v1/chat/completions`) and Responses API (`/v1/responses`)
  - Native Anthropic Messages API (`/v1/messages`)
  - Native Google Gemini API (`/v1beta/models/{model}:generateContent` & `:streamGenerateContent`)
  - Route explicitly via `<node>/<model>` (e.g. `nous/Hermes-4-70B`, `kimi/kimi-k2.5`, `gpu-box/gemma-4-26b`) or seamlessly across local runtimes.
- **Built-In Streamable HTTP MCP Server (`/mcp`):** Exposes `list_fleet`, `delegate`, `delegate_parallel`, and `report_status` over JSON-RPC 2.0 so any MCP-compatible client can discover and delegate to your entire fleet out of the box.
- **Agent Lifecycle Hooks (`/api/v1/hooks/{antigravity,claude-code,generic}`):** Fail-open telemetry receivers let cloud-hosted orchestrators and subagents bloom live on the Swarm canvas even when they do not proxy inference through localhost.
- **Elastic Multi-Core Liquid Glass Swarm Visualizer:**
  - Single centered Core when one orchestrator is active; automatically splits into independent branded Cores when two or more orchestrators work concurrently.
  - Causal lineage tracking promotes delegating endpoints into **Sub-Orchestrators** with Ring-2 branded Subagent Petals, braided throughput conduits, traveling prompt capsules, and live `<think>` / output / TTFT-vs-Decode / 1-click `Copy curl` inspectors.
  - Built-in **Quick-Timelapse Replay** over SQLite history with idle-gap compression.
- **Built-In SQLite Tracing & OTLP Ingest (`POST /v1/traces`):** Always-on local span storage with FTS5 full-text search, parent/child waterfalls, correlated GPU power/temperature/VRAM snapshots, cloud-spend-saved analytics, and JSONL/CSV export — no separate tracing server required.
- **3-Step First-Run Setup Wizard + Auto-Daemon Launch:** Running `murmur` automatically starts `murmurd` if it is not already running (and never interferes with a systemd-managed daemon), opening the Liquid Glass **Connect Your Stack** wizard on fresh installs.

---

## Quick Start

### 1. Build from Source (Rust 1.88+)

```bash
cargo build --release --workspace
install -Dm755 target/release/murmurd ~/.local/bin/murmurd
install -Dm755 target/release/murmur  ~/.local/bin/murmur
install -Dm644 assets/murmur-logo.png ~/.local/share/icons/hicolor/256x256/apps/murmur.png
install -Dm644 contrib/murmur.desktop ~/.local/share/applications/murmur.desktop
```

### 2. Launch

```bash
murmur
```

`murmur` auto-detects whether `murmurd` is already listening on `127.0.0.1:11435`, starts it automatically if needed, and opens the **Connect Your Stack** wizard on a clean install.

### 3. Optional: Run `murmurd` as a systemd User Service

```bash
install -Dm644 contrib/murmurd.service ~/.config/systemd/user/murmurd.service
systemctl --user daemon-reload
systemctl --user enable --now murmurd.service
```

---

## Connect Any Orchestrator

| Orchestrator | Integration Path | Endpoint / Config |
| --- | --- | --- |
| **Antigravity** | Streamable HTTP MCP + Lifecycle Hooks | `http://127.0.0.1:11435/mcp` + `POST /api/v1/hooks/antigravity` |
| **Claude Code** | Anthropic Base URL + Hooks | `ANTHROPIC_BASE_URL=http://127.0.0.1:11435` + `POST /api/v1/hooks/claude-code` |
| **Claude Desktop** | MCP Bridge / Proxy | `http://127.0.0.1:11435/mcp` |
| **ChatGPT / Codex / OpenAI SDK** | OpenAI Base URL | `OPENAI_BASE_URL=http://127.0.0.1:11435/v1` |
| **Cursor** | Streamable HTTP MCP | `http://127.0.0.1:11435/mcp` |
| **Gemini CLI / Google GenAI SDK** | Gemini Base URL | `GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:11435` |
| **Kimi / Moonshot / OpenAI-compat** | OpenAI Base URL | `OPENAI_BASE_URL=http://127.0.0.1:11435/v1` |
| **Custom Agents / Scripts** | Gateway + Generic Hook + OTLP | `/v1/chat/completions`, `/api/v1/hooks/generic`, `/v1/traces` |

Use the in-app **Connect** wizard (Step 3) for 1-click copy snippets or explicit **Preview & Apply (with `.murmur.bak` backup)** auto-configuration.

---

## Configuration (`~/.config/murmur/config.toml`)

Murmur runs with zero configuration required. To customize bind address, engine URLs, retention, appearance, or remote/cloud nodes, edit `~/.config/murmur/config.toml`:

```toml
host = "127.0.0.1"
port = 11435
models_dir = "/path/to/models"
secrets_env_path = "/home/you/.config/murmur/secrets.env"
wake_lock = "on-inference"

[backends]
ollama_url = "http://127.0.0.1:11434"
lmstudio_url = "http://127.0.0.1:1234"
llama_server_url = "http://127.0.0.1:8080"
vllm_url = "http://127.0.0.1:8000"
sglang_url = "http://127.0.0.1:30000"
mlx_url = "http://127.0.0.1:8081"
unsloth_url = "http://127.0.0.1:8888"
strata_url = "http://127.0.0.1:11436"

[storage]
db_path = "/home/you/.local/share/murmur/telemetry_history.sqlite3"
benchmarks_path = "/home/you/.local/share/murmur/model_benchmarks.json"
raw_retention_days = 7
rollup_retention_days = 365

[ui]
accent_preset = "pro-monochrome"
reduce_transparency = false
reduce_motion = false
glass_tint = 0.35

[[remote_nodes]]
name = "nous"
url = "https://inference-api.nousresearch.com/v1"
ephemeral = true
api_key_env = "NOUS_API_KEY"
protocol = "openai"

[[remote_nodes]]
name = "gpu-box"
url = "http://100.64.0.10:11435"
ephemeral = false
protocol = "openai"
```

---

## Security & Safety Design

- **Memory Safety:** `#![forbid(unsafe_code)]` is enforced across `murmur-core`, `murmur-daemon`, and `murmur-gui`.
- **Safe Default Bind:** `murmurd` binds exclusively to `127.0.0.1:11435` unless explicitly configured otherwise.
- **Loopback + CSRF Protection:** Local admin endpoints (`/api/v1/secrets`, `/api/v1/providers/test`, `/api/v1/providers/nodes`, `/api/v1/onboarding/*`) reject non-loopback peers (even if `host = "0.0.0.0"`) and block cross-origin browser `Origin` headers with `403 Forbidden`.
- **Secret Isolation:** API keys saved through the GUI are written atomically to `~/.config/murmur/secrets.env` with `chmod 0600` permissions, wrapped in redacted `SecretString` types, never echoed by API endpoints, and never written to `config.toml` or logs.
- **Non-Destructive Auto-Configure:** Optional orchestrator setup previews exact target files before writing and creates a `.murmur.bak` backup of any pre-existing file.

---

## Workspace Architecture

- `crates/murmur-core`: Config, engine & provider presets, `0600` secret manager, model registry, memory fit analysis, hardware collectors, SQLite telemetry + FTS5 trace store, and shared API/Swarm DTOs.
- `crates/murmur-daemon` (`murmurd`): Axum multi-protocol inference router, Streamable HTTP MCP server, lifecycle hook receivers, OTLP ingest, benchmark runner, wake-lock manager, and WebSocket event broadcaster.
- `crates/murmur-gui` (`murmur`): Native Vulkan/wgpu Liquid Glass desktop app (`rust_glass`), Elastic Multi-Core Swarm visualizer, 3-step Setup Wizard, Slots, Performance, Models & Settings, Benchmarks, and Traces tabs.

---

## License

Released under the **MIT + NO CLAUDE License (`MITNC-1.0`)**. See [LICENSE](LICENSE) for full terms.
