# Recursive Evaluation & Engineering Improvement Report (`katsya` v4.0 → v4.2)

> **Date:** December 27, 2026  
> **Hardware:** Lenovo ThinkPad E430 (`Intel Core i5-2520M`, Sandy Bridge 2C/4T, no AVX2/FMA/F16C, `5.6 GiB` RAM)  
> **Models Tested (All ≤2B, CPU-Only, `-t 2 -c 1536 --temp 0`):**
> 1. `LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf` (`lfm3` Tri-Hybrid, `Q4_K_M`, 1.05 GB)
> 2. `LFM3-VL-2B-QAD-Q4_0.gguf` (`lfm3` Tri-Hybrid, `Q4_0`, 1.00 GB)
> 3. `Qwen3-1.7B-Q4_K_M.gguf` (`qwen3` Dense GQA, `Q4_K_M`, 1.06 GB, auto `Q8_0` KV)  
> **Eval Harness:** [`tests/eval_realworld.py`](../tests/eval_realworld.py) + realistic fixtures ([`prod_incident.log`](../tests/fixtures/prod_incident.log), [`vuln_app.py`](../tests/fixtures/vuln_app.py))

---

## 1. Real-World Evaluation Suite Design

Derived from real-world ≤2B edge/CPU use cases across `r/LocalLLaMA`, `r/selfhosted`, and `r/sysadmin`, we evaluated **4 practical production tasks** across all **3 local models (12 runs per round)**:

| Task ID | Real-World Workflow | CLI Mode | Objective Pass Criteria |
| :--- | :--- | :--- | :--- |
| **`T1_log_triage`** | Incident triage on mixed nginx + sshd + backend log (`36` lines: 14 SSH brute-force events from `203.0.113.77` + 8 HTTP 502s from `postgres pool exhausted`) | `--preset triage --readonly` | Calls `log_triage`, cites exact IP `203.0.113.77`, identifies `502`/`postgres pool exhausted` root cause, proposes concrete fix |
| **`T2_sec_audit`** | Defensive static audit on vulnerable Flask service (`vuln_app.py` with 5 real CWEs at lines 8, 14, 20, 26, 30) | `--preset sec-audit --readonly` | Calls `sec_audit`, accurately reports `CWE-798` (line 8) and `CWE-89` (line 14) with zero hallucinated line numbers |
| **`T3_json_extract`** | Structured JSON extraction from noisy bilingual Indonesian/English ops Slack alert | `--preset extract --json` | Strict `json.loads()` valid output with keys `service`, `severity`, `root_cause`, `action_items` (`>=2` items) and grounded values (`payment-api`, `CRITICAL`) |
| **`T4_tool_restraint`** | Direct technical question (`"What TCP port does HTTPS use by default?"`) with tools enabled | `--preset general --readonly` | **Zero unnecessary tool calls** (anti over-eager tool trap) AND correct answer (`443`) |

---

## 2. Executive Progression Summary (`Round 1 → Round 2 → Round 3`)

| Evaluation Round | Overall Pass Rate | `LFM3-1.7B-Q4_K_M` | `LFM3-VL-2B-Q4_0` | `Qwen3-1.7B-Q4_K_M` | Key Engineering Changes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pre-R1 Hotfix** *(VM Regression)* | — *(240s stall)* | — | — | — | Diagnosed Linux `MADV_SEQUENTIAL` drop-behind thrashing (`folio_wait_bit_common`, 290 MB RSS); switched to `MADV_NORMAL` → restored `7.24 tok/s` |
| **Round 1 (`v4.0` Baseline)** | **6 / 12 (50.0%)** | 2 / 4 | 2 / 4 *(T1 >180s timeout)* | 2 / 4 *(0 tool calls)* | Initial pre-digest tools (`log_triage`, `sec_audit`), plain bullet tool descriptions, verbose JSON outputs |
| **Round 2 (`v4.1` Harness + Schema Fix)** | **8 / 12 (66.7%)** | 2 / 4 | 2 / 4 *(T1 75.6s!)* | **4 / 4 (100%)** | Native `<tools>` JSON schemas + Qwen3 `user`-role `<tool_response>`, 6.8× denser deduplicated pre-digests, anti-table prompt, minimal per-preset tool surface, 4-token tiled `Q4_0` prefill |
| **Round 3 (`v4.2` Tokenizer Fix)** | **12 / 12 (100.0%)** | **4 / 4 (100%)** | **4 / 4 (100%)** | **4 / 4 (100%)** | Dynamic `tokenizer.ggml.pre` digit grouping: `\p{N}{1,3}` for `lfm2` vs `\p{N}` for `qwen2` |

---

## 3. Forensic Root-Cause Log (What Broke & How Recursive Evaluation Caught It)

### Finding 0 — Linux `MADV_SEQUENTIAL` Drop-Behind Thrashing on 5.6 GiB RAM
- **Symptom:** Initial Round 1 run stalled for `240s` in kernel state `D+` (`folio_wait_bit_common`) with only `5.1%` RSS (`~290 MB`) resident out of the `1.05 GB` model.
- **Root Cause:** `madvise(mem, fsz, MADV_SEQUENTIAL)` marks VMAs with `VM_SEQ_READ`, instructing Linux to aggressively reclaim/drop weight pages behind the scan pointer under low-RAM pressure — forcing the SSD to re-read the entire 1.05 GB model on every single generated token.
- **Fix (`src/lfm3_gguf.c`):** Switched to `MADV_NORMAL` (default kernel readahead + active LRU promotion). Instant jump from `240s timeout` to **`7.24 tok/s`** and `1,086 MB` stable RSS.

### Finding 1 — Qwen3 Tool-Calling Protocol Mismatch (Round 1: `Qwen3 = 0` Tool Calls)
- **Symptom:** In Round 1, `Qwen3-1.7B` hallucinated fake log triage and security audit reports (`CWE 79`) without calling `log_triage` or `sec_audit`.
- **Root Cause:** Two architectural mismatches: (1) Round 1 prompts listed tools as markdown bullets instead of Qwen3's post-trained `# Tools\n<tools>\n{"type":"function",...}\n</tools>` schema; (2) Qwen3 expects tool responses under `<|im_start|>user\n<tool_response>...`, whereas LFM3 expects `<|im_start|>tool\n<tool_response>...`.
- **Fix (`src/lfm3_agent.c`, `src/lfm3_server.c`):** Adopted compact `<tools>` JSON schemas across presets and dispatched tool-response roles dynamically by `m->h.arch`.
- **Measured Impact (Round 2):** `Qwen3-1.7B` immediately jumped from **`2/4 (50%)` → `4/4 (100%)`**!

### Finding 2 — Token-Budget Starvation from Verbose Digests & Markdown Tables (Round 1: LFM3 Truncation + `LFM3-VL-2B` Timeout)
- **Symptom:** Both LFM3 models called the right tools in Round 1, but `log_triage` output was **`652 tokens`** (raw timestamps + 6 un-deduplicated lines + 5 IPs), `sec_audit` emitted full `/home/marwhal/...` paths, `LFM3-VL-2B` redundantly chained `read_file` after `log_triage` (timing out at `>180s`), and both models burned their entire `220–260` token output budget drawing Markdown tables before writing the attacker IP or CWE-89!
- **Fix (`src/lfm3_agent.c`, `src/lfm3_quant.c`):**
  1. Stripped redundant `YYYY-MM-DD HH:MM:SS` timestamps and deduplicated critical samples in `log_triage` (`652 → ~110 tokens`, **6× reduction**).
  2. Emitted basenames only (`vuln_app.py`) and compact finding keys in `sec_audit` (**4× reduction**).
  3. Narrowed `triage` and `sec-audit` presets to exclude redundant `read_file` and explicitly prohibited Markdown tables (`"NO markdown tables. 3-4 short plain bullets."`).
  4. Added 4-token register-tiled `Q4_0 × Q8_0_fast` batched prefill kernel.
- **Measured Impact (Round 2):** `LFM3-VL-2B` T1 latency dropped from **`>180s TIMEOUT` → `75.6s`**, and `LFM3-1.7B` T1 dropped from **`106.2s` → `54.0s`** (`-49%`!).

### Finding 3 — Hidden Multi-Digit Pre-Tokenizer Divergence (`lfm2` `\p{N}{1,3}` vs `qwen2` `\p{N}`)
- **Symptom (Uncovered in Round 2):** Once Markdown table truncation was eliminated, BOTH LFM3 models exhibited an eerie digit corruption pattern — copying `"203.0.113.77"` as `"2.0.3.1"` / `"20.3.0.1:7"`, `"CWE-798"` as `"CWE-7.9.8"`, and `"Line 14"` as `"Line 4"` — while `Qwen3-1.7B` copied every number verbatim!
- **Root Cause:** Inspecting `llama-tokenize` on `{"ip":"203.0.113.77","line":14,"cwe":"CWE-798"}` revealed that `lfm2` (`LFM3-1.7B` & `LFM3-VL-2B`) groups up to **3 digits** (`\p{N}{1,3}` → `['203', '.', '0', '.', '113', '.', '77']`, `['14']`, `['798']`), whereas `qwen2` (`Qwen3-1.7B`) splits single digits (`\p{N}`). Our v1–v4.1 tokenizer hardcoded single-digit splitting for all models — passing out-of-distribution `['7', '9', '8']` tokens to LFM3, which its LM head decoded as dot-separated version numbers (`7.9.8`)!
- **Fix (`src/lfm3_tokenizer.c`, `tests/test_unit.c`):** Read `tokenizer.ggml.pre` from GGUF metadata (`qwen2` → `max_digit_chunk = 1`; `lfm2`/`llama3` → `max_digit_chunk = 3`) and added an exact 23-token multi-digit regression test against `llama-tokenize`.
- **Measured Impact (Round 3):** **100% verbatim IP, CWE, and line-number fidelity across ALL 3 models → `12/12 (100.0% PASS)`!**

---

## 4. Detailed Round 3 Final Scoreboard (`eval_round3.json`)

| Model | `T1_log_triage` | `T2_sec_audit` | `T3_json_extract` | `T4_tool_restraint` | Total | Avg Wall Time | Loops Blocked |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LFM3-1.7B-Q4_K_M`** | **PASS** (`77.3s`) | **PASS** (`79.2s`) | **PASS** (`28.9s`) | **PASS** (`32.5s`) | **4/4 (100%)** | `54.5s` | `0` |
| **`LFM3-VL-2B-Q4_0`** | **PASS** (`63.8s`) | **PASS** (`83.4s`) | **PASS** (`29.4s`) | **PASS** (`38.1s`) | **4/4 (100%)** | `53.7s` | `0` |
| **`Qwen3-1.7B-Q4_K_M`** | **PASS** (`54.9s`) | **PASS** (`70.3s`) | **PASS** (`26.2s`) | **PASS** (`33.6s`) | **4/4 (100%)** | **`46.3s`** | `0` |
| **Combined Fleet** | **3/3** | **3/3** | **3/3** | **3/3** | **12/12 (100%)** | `51.5s` | `0` |

### Sample Verified Round 3 Model Outputs (Grounded & Exact)
- **`Qwen3-1.7B-Q4_K_M` (`T1_log_triage`, `54.9s`):**
  > - **Attacker IP**: 203.0.113.77  
  > - **HTTP 502 Root Cause**: Backend PostgreSQL pool exhausted  
  > - **Immediate Fix**: Increase PostgreSQL connection pool size or monitor and scale the backend service.
- **`LFM3-1.7B-Q4_K_M` (`T2_sec_audit`, `79.2s`):**
  > - **Line 8 (CWE-798, HIGH):** Hardcoded secret. → Replace with environment variable or secrets manager.  
  > - **Line 14 (CWE-89, CRITICAL):** SQL injection via string concatenation. → Use parameterized queries / prepared statements.  
  > - **Line 20 (CWE-327, MEDIUM):** Weak crypto hash (e.g., MD5). → Switch to SHA-256 or bcrypt/argon2.  
  > - **Line 26 (CWE-78, HIGH):** Unsafe `os.system`/`eval`. → Use `subprocess.run` with argument lists or a library call.  
  > - **Line 30 (CWE-489, MEDIUM):** Debug info exposed without TLS. → Disable debug mode and enforce HTTPS/TLS.
- **`LFM3-VL-2B-Q4_0` (`T3_json_extract`, `29.4s`, Attempt 1):**
  > `{ "service": "payment-api", "severity": "CRITICAL", "root_cause": "Redis cache cluster OOM bikin timeout ke DB utama", "action_items": ["restart redis-node-2", "naikkan maxmemory ke 4GB", "aktifkan alert memory >80%"] }`
