# Agentic Harness & OpenAI Server Guide — `katsya`

`katsya` separates the pure inference runtime (`libkatsya.a` + `katsya` `~151 KB`) from the companion micro-agent (`katsya-agent` `~160 KB`), delivering **both** without Node.js/Python dependencies:
1. A **Pi-inspired native C11 Agentic Harness** (`katsya-agent`), and
2. A **zero-dependency POSIX HTTP/1.1 OpenAI-compatible API server** (`katsya serve`) with non-blocking `/health`, opt-in `--cors-origin`, SSE streaming, Bearer auth, and full `pi` / `omp` compatibility.

---

## 1. Native C11 Agentic Harness (`katsya-agent`)

### Architecture
```
User Prompt (REPL or --print)
   │
   ▼
[Compact Static System Prefix (<140 tokens) — cached once in ShortConv + KV state]
   │
   ▼  (Tool-Execution Loop: up to max_steps turns)
[LFM3 Incremental Forward (zero re-prefill of history!)]
   │
   ├── No <tool_call> emitted ──▶ Stream final answer to stdout & wait for next turn
   │
   └── <tool_call> detected (outside <think>)
         │
         ▼
   [Dual-Format Tool Parser]
     • Format A (Hermes/Pi XML-JSON): <tool_call>{"name":"...","arguments":{...}}</tool_call>
     • Format B (LFM3 Native XML):    <tool_call><function=name><parameter=k>v</parameter></function></tool_call>
         │
         ▼
   [Optional --safe Interactive Approval Gate (for bash / write_file / edit_file)]
         │
         ▼
   [Native POSIX C Tool Executor]
     read_file · write_file · edit_file · list_dir · grep_search · bash
         │
         ▼
   [Feed <|im_start|>tool\n<tool_response>{...}</tool_response><|im_end|> back into live state]
```

### Built-In Pure-C Tools (9 Native POSIX + Pre-Digest Tools)

| Tool | Parameters | Category & Guardrails |
| :--- | :--- | :--- |
| **`log_triage`** | `path`, `max_lines` | **Pre-Digest (<120 tok):** Streaming C analyzer counting errors/5xx/auth-fails/OOM, top offending IPv4s, and deduplicated timestamp-stripped critical samples |
| **`sec_audit`** | `path` | **Pre-Digest (<130 tok):** Deterministic C static defensive scanner (`CWE-798`, `CWE-89`, `CWE-78`, `CWE-327`, `CWE-489`, `CWE-732`) returning basename + exact line numbers |
| **`sys_diag`** | *(none)* | **Pre-Digest (Zero-Shell):** Safe read-only Linux `/proc/meminfo`, `/proc/loadavg`, `statvfs` telemetry |
| `read_file` | `path`, `start_line`, `end_line` | Line-accurate reader with 6 KB output truncation & alias normalization (`file_path`/`filename`) |
| `write_file` | `path`, `content` | Verified write/close, `--safe` confirmation, hard-blocked under `--readonly` |
| `edit_file` | `path`, `target`, `replacement` | Exact substring patcher (up to 2 MB file), `--safe` confirmation, hard-blocked under `--readonly` |
| `list_dir` | `path` | POSIX `opendir/readdir` with `stat()` fallback on `DT_UNKNOWN` filesystems |
| `grep_search` | `pattern`, `path` | Recursive C substring scanner (skips `.git`, `build`, `node_modules`, >512 KB files) |
| `bash` | `command` | POSIX `fork/exec/pipe` + `setpgid` + `poll()` timeout (`kill(-pid, SIGKILL)`) + `--safe`, hard-blocked under `--readonly` |

### Tiny-Model (≤2B) Reliability Engine (`v4.2`)
- **Workflow Presets (`--preset`):** `triage`, `sec-audit`, `code-fix`, `extract`, `general` — each injects a focused `<200`-token static prompt using native `<tools>` JSON schemas (compatible with both Qwen3 and LFM3) exposing only the 1–3 relevant tools to eliminate the over-eager tool trap.
- **Arch-Aware ChatML & Tool-Response Dispatch:** Automatically uses `<|im_start|>user\n<tool_response>...` for `Qwen3` and `<|im_start|>tool\n<tool_response>...` for `LFM3`.
- **Self-Healing Tool Parser:** Handles XML-JSON, LFM3 `<function=><parameter=>`, markdown-fenced tool blocks, missing `</tool_call>` at EOF, parameter aliases (`file_path`/`cmd`/`query`), and bare-JSON fallback for known tools.
- **Duplicate-Call Loop Breaker:** Tracks FNV-1a 64-bit hashes of `(tool, normalized_args)` per turn and blocks identical repeated calls with a concise corrective prompt.
- **Strict `--json` Extraction Mode:** Strips prose/fences, validates syntax with a recursive JSON validator (`lfm3_extract_valid_json`), and automatically triggers 1 self-repair retry if invalid.
- **Read-Only Sandbox (`--readonly`):** Hard-disables `write_file`, `edit_file`, and `bash` for safe production auditing and cron log triage.

### Key Harness Features
- **Static Prefix Caching:** The system prompt contains zero timestamps or dynamic noise, keeping ShortConv and KV states valid across turns without recomputing history.
- **Thought Isolation:** `<think>...</think>` reasoning blocks are separated from tool execution; hypothetical `<tool_call>` mentions inside `<think>` never trigger execution.
- **Session Transcripts:** Pass `--session transcript.jsonl` to log every `user`, `assistant`, and `tool` turn as structured JSONL.
- **Interactive REPL Commands:** `/clear` (reset KV/ShortConv state to system prefix), `/stats` (print live context usage, heap bytes, thread count, SIMD ISA), `/exit`.

### Usage Examples
```bash
# Interactive coding/security learning agent with approval gate (--safe)
./build/katsya-agent agent -m /path/to/model.gguf \
  -t 2 -c 2048 --safe --workdir .

# One-shot autonomous task (--print) with JSONL transcript
./build/katsya-agent agent -m /path/to/model.gguf \
  -t 2 -c 2048 --workdir . --session /tmp/agent.jsonl \
  --print "List the files in the current directory and inspect Makefile."
```

---

## 2. Embedded OpenAI-Compatible HTTP Server (`katsya serve`)

If you prefer using external harnesses like **`pi`** or **`omp`**, `katsya serve` exposes an OpenAI-compatible HTTP/1.1 API using raw POSIX sockets (zero libcurl/libuv/httplib dependencies).

### Supported Endpoints & Capabilities
- `GET /health` — Non-blocking liveness check (`{"status":"ok","engine":"katsya","busy":false}`) that responds immediately even while `/v1/chat/completions` holds inference lock
- `OPTIONS` / CORS — Disabled by default; opt-in via `--cors-origin <origin>`
- `GET /v1/models` — Model discovery (protected by Bearer auth when `--api-key` is set)
- `POST /v1/chat/completions`:
  - **Authentication:** Optional `Authorization: Bearer <token>` enforcement
  - **Request Framing:** Supports both `Content-Length` and `Transfer-Encoding: chunked` (used by Node.js/Undici/Bun) with 2 MB cap (`413 Payload Too Large`) and 30s socket timeouts
  - **Tool Definitions:** Automatically injects OpenAI `"tools"` schemas into the LFM3 system prompt
  - **Multi-Turn Serialization:** Supports `system`/`developer` roles, string or array `content` parts, assistant `tool_calls` history, and `tool` `<tool_response>` wrapping with **prefix KV/ShortConv cache reuse**
  - **SSE Streaming (`stream: true`):** Emits initial `role: "assistant"` delta, UTF-8 boundary-safe text deltas, `reasoning_content` for `<think>` blocks, OpenAI `delta.tool_calls` for parsed `<tool_call>` payloads, accurate `finish_reason` (`stop` / `tool_calls` / `length`), final `usage` chunk, and instant cancellation on client disconnect

### Connecting `pi` to `katsya serve`

1. Start `katsya serve`:
   ```bash
   ./build/katsya serve \
     -m /path/to/model.gguf \
     -t 2 -c 2048 --host 127.0.0.1 --port 8081 --api-key sk-katsya-local --model-name lfm3-1.7b
   ```
2. Add a provider entry in `~/.pi/agent/models.json` under `"providers"`:
   ```json
   "katsya-local": {
     "name": "katsya Pure-C Engine",
     "baseUrl": "http://127.0.0.1:8081/v1",
     "api": "openai-completions",
     "apiKey": "sk-katsya-local",
     "authHeader": true,
     "models": [
       {
         "id": "lfm3-1.7b",
         "name": "LFM3-1.7B (katsya)",
         "reasoning": true,
         "input": ["text"],
         "contextWindow": 2048,
         "maxTokens": 1024,
         "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
       }
     ]
   }
   ```
3. Run `pi`:
   ```bash
   pi --model katsya-local/lfm3-1.7b -p "Summarize the architecture of this repo."
   ```
