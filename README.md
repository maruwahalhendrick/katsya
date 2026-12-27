# `katsya` — Ultra-Lightweight Pure-C11 Tiny-Model (≤2B) Inference Engine & Agentic Harness

`katsya` is a standalone, zero-dependency **C11 multi-architecture LLM inference engine**, **tiny-model real-world agentic harness**, and **OpenAI-compatible HTTP/SSE server** purpose-built for **≤2B models (`LFM3` Tri-Hybrid & `Qwen3` Dense GQA)** running on **legacy / constrained CPU hardware** (e.g., 2011 Intel Sandy Bridge laptops with **no AVX2/FMA/F16C** and **4–8 GiB RAM**).

It compiles into a single **`181 KB` ELF binary** (`-lm -lpthread` only — **79.4× smaller** than `llama.cpp` core server libraries), beats `llama.cpp` on `Q4_0` prefill by **+35% to +49%**, slashes `Qwen3-1.7B` KV RAM by **46.6% (`-105 MB`)** via native SSSE3 `Q8_0` KV cache, and achieves **12/12 (100%)** on real-world edge ops & security triage evaluations across all three local ≤2B models.

---

## Key Capabilities (`v4.3`)

- **4-Architecture Pure-C11 Engine (`189 KB` Binary, `14–57 ms` Cold Load):**
  - **Liquid AI `LFM3` Tri-Hybrid** (`ShortConv L=7` + `SWA W=256` + Global Partial-RoPE Attention + `attn_gate`) — validated on `LFM3-1.7B-Q4_K_M` & `LFM3-VL-2B-Q4_0` (**4/4 PASS**).
  - **Alibaba `Qwen3` Dense GQA + QK-Norm** — validated on `Qwen3-1.7B-Q4_K_M` (**4/4 PASS**, `-105 MB` RAM via auto `Q8_0` KV).
  - **Alibaba `Qwen2.5` Dense GQA + Q/K/V Biases** — validated on `Qwen2.5-1.5B-Instruct-Q4_K_M` (**3/4 PASS**, `940 MiB` Peak RSS, `-79.7 MiB` vs `llama.cpp`).
  - **Meta `Llama-3.2` & HuggingFace `SmolLM2` (`llama` arch, paired RoPE + auto Llama-3/ChatML templates)** — validated on `Llama-3.2-1B-Instruct-Q4_K_M` (`791 MiB` Peak RSS, `19.4s` bilingual JSON!) & `SmolLM2-1.7B-Instruct-Q4_K_M`.
- **Sandy Bridge SIMD Kernels (SSSE3/SSE4.1 + AVX1 + 256 KB FP16 LUT):**
  - Branchless 32-bit `Q4_K × Q8_K`, single-hsum `Q6_K × Q8_K`, zero-`_mm_sign_epi8` 4-token tiled `Q4_0 × Q8_0_fast`, lock-free spin-wait worker pool, and **native `Q8_0` KV cache** (`--kv-q8`, auto-ON for Qwen3) with overflow-free SSSE3 signed int8 attention + SSE4.1 AXPY.
- **Exact Multi-Family BPE Tokenizer:** Automatically adapts digit chunking from `tokenizer.ggml.pre` (`\p{N}{1,3}` for `lfm2`, `\p{N}` for `qwen2`) with **100% exact token-for-token parity** against `llama-tokenize`.
- **Tiny-Model Real-World Agentic Harness (`katsya agent`):**
  - **Deterministic C Pre-Digest Tools** (`log_triage`, `sec_audit`, `sys_diag`) compress massive logs/codebases into `<120`-token exact JSON digests so ≤2B models never hallucinate IP addresses, CWEs, or line numbers.
  - **6 Coding/Ops Tools:** `read_file`, `write_file`, `edit_file`, `list_dir`, `grep_search`, `bash` (with `setpgid` timeout kill, `--safe` prompt, and `--readonly` hard sandbox).
  - **Tiny-Model Reliability Engine:** Self-healing dual-format tool parser (strips markdown fences, recovers EOF, normalizes parameter aliases, bare-JSON fallback), FNV-1a duplicate-call loop breaker, focused `<200`-token presets (`--preset triage|sec-audit|code-fix|extract|general`), and strict `--json` validator with automatic retry.
- **Embedded OpenAI-Compatible Server (`katsya serve`):** Zero-dependency HTTP/1.1 + SSE streaming, Bearer auth, chunked transfer, `<tools>` injection, `reasoning_content`, `delta.tool_calls`, prefix KV reuse, verified live with `pi` CLI v1.10.0.

---

## Quick Start

### 1. Build & Run Full Unit Suite (Release or ASan+UBSan)
```bash
make all test
make debug && ./build/test_unit
```

### 2. Inspect Any Supported GGUF (`LFM3` or `Qwen3`)
```bash
./build/katsya inspect -m /home/marwhal/models/bench-tmp/Qwen3-1.7B-Q4_K_M.gguf
```

### 3. Real-World Tiny-Model Agent Workflows (`--preset`)
```bash
# Incident Log Triage (read-only sandbox, auto Q8_0 KV on Qwen3)
./build/katsya agent -m /home/marwhal/models/bench-tmp/Qwen3-1.7B-Q4_K_M.gguf \
  -t 2 -c 1536 --temp 0 --preset triage --readonly --workdir tests/fixtures \
  --print "Triage prod_incident.log. Identify the SSH brute-force attacker IP, HTTP 502 root cause, and one fix."

# Defensive Security Audit (exact file:line CWE reporting)
./build/katsya agent -m /home/marwhal/models/lfm3-1.7b-pi-tek/LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf \
  -t 2 -c 1536 --temp 0 --preset sec-audit --readonly --workdir tests/fixtures \
  --print "Run a defensive security audit on vuln_app.py."

# Strict JSON Extraction Pipeline (auto-validates & retries if invalid)
./build/katsya agent -m /home/marwhal/models/lfm3-vl-2b/LFM3-VL-2B-QAD-Q4_0.gguf \
  -t 2 -c 1536 --temp 0 --preset extract --json \
  --print "Extract JSON {service, severity, root_cause, action_items}: payment-api CRITICAL Redis OOM..."
```

### 4. Benchmark & OpenAI Server (`pi` / `omp` Compatible)
```bash
./build/katsya bench -m /home/marwhal/models/bench-tmp/Qwen3-1.7B-Q4_K_M.gguf -t 2 -c 2048 --kv-q8
./build/katsya serve -m /home/marwhal/models/lfm3-1.7b-pi-tek/LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf \
  -t 2 -c 2048 --host 127.0.0.1 --port 8081 --api-key sk-katsya-local
```

---

## Industry-Standard Documentation Suite

- [Architecture & SIMD Engineering (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [Agentic Harness & `pi`/`omp` Server Guide (`docs/AGENTIC_HARNESS.md`)](docs/AGENTIC_HARNESS.md)
- [3-Model Benchmark Report vs `llama.cpp` (`docs/BENCHMARK_REPORT.md`)](docs/BENCHMARK_REPORT.md)
- [Recursive Real-World Evaluation Report (`docs/RECURSIVE_EVAL_REPORT.md`)](docs/RECURSIVE_EVAL_REPORT.md)
- [Product Strategy, Scalability & Novelty Analysis (`docs/PRODUCT_STRATEGY_AND_NOVELTY.md`)](docs/PRODUCT_STRATEGY_AND_NOVELTY.md)
- [Empirical Cactus Needle-3 vs `katsya` + `LFM3-1.7B` Report (`docs/NEEDLE3_VS_LFM3_REPORT.md`)](docs/NEEDLE3_VS_LFM3_REPORT.md)
- [Interactive Storybook HTML Dashboard (`visual_report.html`)](visual_report.html)
