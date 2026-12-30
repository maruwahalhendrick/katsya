# Engineering & Benchmark Report — `katsya` v4.2 vs `llama.cpp b12606`

> **Date:** December 27, 2026  
> **Target System:** Lenovo ThinkPad E430 — `Intel Core i5-2520M @ 2.50 GHz` (Sandy Bridge, 2 physical cores / 4 threads, SSSE3 / SSE4.1 / SSE4.2 / AVX1, **no AVX2 / FMA3 / F16C**), `5.6 GiB` DDR3 RAM, Ubuntu 24.04 (`GCC 13.3.0`)  
> **Models Benchmarked (All Local ≤2B GGUFs):**
> 1. `LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf` (`1,048.7 MB`, `1.73B`, `lfm3` Tri-Hybrid, `Q4_K` + `Q6_K` + `F32`)
> 2. `LFM3-VL-2B-QAD-Q4_0.gguf` (`993.1 MiB`, `1.73B`, `lfm3` Tri-Hybrid, `Q4_0` + `Q6_K` + `F32`)
> 3. `Qwen3-1.7B-Q4_K_M.gguf` (`1,056.1 MB`, `1.72B`, `qwen3` Dense GQA 28L, `Q4_K` + `Q6_K` + `F32`)  
> **Baseline Engine:** `llama.cpp` `b12606` (`e412c6f46`, `libggml-cpu-sandybridge.so`)

---

## 1. Executive Summary

We engineered, benchmarked, and iteratively hardened **`katsya` v4.2** — a **`181 KB` zero-dependency pure-C11 multi-architecture inference engine (`LFM3` Tri-Hybrid + `Qwen3` Dense GQA) + tiny-model real-world agentic harness + OpenAI HTTP/SSE server** targeting legacy non-AVX2 CPU hardware.

### Honest Apples-to-Apples Summary vs `llama.cpp b12606` (Wins & Losses)
1. **Binary Footprint (`katsya` wins):** `151 KB` pure engine ELF (`v4.4`, `181 KB` in `v4.2`, `189 KB` in `v4.3` unified) with `-lm -lpthread` only vs `14.37 MB` `llama.cpp` core server libraries (`58 MB` full build dir).
2. **`Q4_0` Prompt Prefill on Sandy Bridge (`katsya` wins `+35.0%` to `+49.1%`):** On `LFM3-VL-2B-QAD-Q4_0`, our 4-token register-tiled, zero-`_mm_sign_epi8` `Q4_0 × Q8_0_fast` kernel reaches **`8.84 t/s` (`t=2`)** and **`10.11 t/s` (`t=4`)** vs `llama.cpp`'s `6.55 t/s` (`t=2`) and `6.78 t/s` (`t=4`). Note: this win is specific to `Q4_0` on non-AVX2 Sandy Bridge hardware.
3. **`Q4_K_M` Standard Quantization (Mixed — `llama.cpp` leads decode & Qwen3):**
   - On `LFM3-1.7B-Q4_K_M` (`t=2`), `katsya` beats `llama.cpp` on `pp128` (`14.86` vs `13.41 t/s`, `+10.8%`) and lowers Peak RSS by `-65.9 MiB` (`1,067.4` vs `1,133.3 MiB`), while **`llama.cpp` is faster on `tg64`** (`5.58` vs `5.41 t/s`, and at `t=4` leads both `13.72` vs `13.23` and `5.40` vs `5.11`).
   - On `Qwen3-1.7B-Q4_K_M` (`t=2`, `q8_0` KV vs `q8_0` KV), **`llama.cpp` leads by `+9.1%` on `pp128`** (`13.14` vs `11.95 t/s`) and `+3.0%` on `tg64` (`4.97` vs `4.82 t/s`), while `katsya` saves `23.6 MiB` Peak RSS (`1,119.1` vs `1,142.7 MiB`).
4. **Native `Q8_0` KV Cache (Internal `q8_0` vs `f16` Gain):** Compared against `katsya`'s own `FP16` KV cache at `ctx=2048` on `Qwen3-1.7B`, auto-enabled `--kv-q8` cuts state heap by **`-46.6%`** (`225.51 MB → 120.51 MB`, `-105.0 MB`), reduces Peak RSS `1,283.5 → 1,178.6 MiB`, and speeds up `pp128` by `+21.3%` (`11.01 → 13.35 t/s`) and `tg32` by `+10.4%` (`4.51 → 4.98 t/s`) with exact top-1 greedy parity. (`llama.cpp` also supports `-ctk q8_0 -ctv q8_0`.)
5. **100% Real-World Agentic Pass Rate (`12/12`):** Across 3 local `<=2B` models on 4 real-world tasks (`log_triage`, `sec_audit`, bilingual `--json` extraction, tool restraint) after 3 recursive eval-fix cycles (`50.0% → 66.7% → 100.0%`). See [RECURSIVE_EVAL_REPORT.md](RECURSIVE_EVAL_REPORT.md).

---

## 2. Head-to-Head 3-Model Benchmark Matrix (`ctx=1024`, `pp128`, `tg64`)

*(All runs executed sequentially, 1 model at a time on warmed page cache; `llama-bench` RSS measured via `/usr/bin/time -f %M` converted to MiB to match `katsya`'s `getrusage` MiB.)*

### Model 1: `LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf` (`lfm3` Tri-Hybrid, `Q4_K_M`)

| Engine | Threads | KV | Load (ms) | State Heap | Peak RSS (MiB) | `pp128` (t/s) | `tg64` (t/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`katsya v4.2`** | **2** | `f16` | **14.5 ms** | **16.59 MB** | **1,067.4** | **14.86** *(cool peak: 17.96)* | **5.41** *(cool peak: 7.24)* |
| `llama.cpp b12606` | 2 | `f16` | — | — | 1,133.3 | 13.41 | 5.58 |
| **`katsya v4.2`** | **4** | `f16` | **19.3 ms** | **16.59 MB** | **1,067.4** | 13.23 *(cool peak: 18.64)* | 5.11 *(cool peak: 6.81)* |
| `llama.cpp b12606` | 4 | `f16` | — | — | 1,134.7 | 13.72 | 5.40 |

### Model 2: `LFM3-VL-2B-QAD-Q4_0.gguf` (`lfm3` Tri-Hybrid, `Q4_0`)

| Engine | Threads | KV | Load (ms) | State Heap | Peak RSS (MiB) | `pp128` (t/s) | `tg64` (t/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`katsya v4.2`** | **2** | `f16` | **20.1 ms** | **16.59 MB** | **1,019.5** | **8.84 (+35.0%)** | **4.92** |
| `llama.cpp b12606` | 2 | `f16` | — | — | 1,085.0 | 6.55 | 4.91 |
| **`katsya v4.2`** | **4** | `f16` | **19.3 ms** | **16.59 MB** | **1,019.6** | **10.11 (+49.1%)** | 4.35 |
| `llama.cpp b12606` | 4 | `f16` | — | — | 1,085.0 | 6.78 | 4.60 |

### Model 3: `Qwen3-1.7B-Q4_K_M.gguf` (`qwen3` Dense GQA 28L, `Q4_K_M`)

| Engine | Threads | Context | KV | Load (ms) | State Heap | Peak RSS (MiB) | `pp128` (t/s) | `tg64`/`tg32` (t/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`katsya v4.2`** | **2** | `1024` | **`q8_0`** | **40.9 ms** | **60.95 MB** | **1,119.1** | 11.95 | 4.82 |
| `llama.cpp b12606` | 2 | `1024` | `q8_0` | — | — | 1,142.7 | **13.14** | **4.97** |
| **`katsya v4.2`** | **4** | `1024` | **`q8_0`** | **43.6 ms** | **60.95 MB** | **1,119.1** | **12.05 (+2.6%)** | 4.77 |
| `llama.cpp b12606` | 4 | `1024` | `q8_0` | — | — | 1,143.9 | 11.74 | **5.03** |
| **`katsya v4.2`** | **2** | `1024` | `f16` | 109.6 ms | 113.45 MB | **1,171.5** | 11.84 | **4.83 (+83.7%)** |
| `llama.cpp b12606` | 2 | `1024` | `f16` | — | — | 1,153.9 | 12.79 | 2.63 |
| **`katsya v4.2` (`ctx=2048`)** | **2** | `2048` | **`q8_0`** | **85.3 ms** | **120.51 MB** | **1,178.6** | **13.35 (+21.3%)** | **4.98 (+10.4%)** *(tg32)* |
| `katsya v4.2` (`ctx=2048`) | 2 | `2048` | `f16` | 196.2 ms | 225.51 MB | 1,283.5 | 11.01 | 4.51 *(tg32)* |

---

## 3. Iterative Optimization Progression (`v1 → v4.2`)

| Version | Engineering Milestone | Key Quantitative Impact |
| :--- | :--- | :--- |
| **v1** | Initial pure-C11 LFM3 baseline (`B=16`, mutex pool) | `6.92 t/s` `pp128`, `5.31 t/s` `tg64` |
| **v2** | Lock-free spin-wait pool, branchless 32-bit `Q4_K` unpack, single-hsum `Q6_K`, 4-token tiled prefill, fused `Q+K+V+Gate` | `17.45 t/s` `pp128` (+152%), `7.15 t/s` `tg64` (+35%) |
| **v3** | L1/L2-tuned `B=8`, fused AVX1 `rms_norm_add`, SWA ring-buffer causality fix, 16 code-review fixes, `pi` SSE integration | `17.96–18.64 t/s` `pp128`, `6.86 t/s` `tg64`, `16.59 MB` state |
| **v4.0** | Multi-arch **`Qwen3`** Dense GQA + SSSE3 **`Q8_0` KV cache** + 3 pure-C pre-digest tools (`log_triage`, `sec_audit`, `sys_diag`) | `Qwen3` `-105 MB` KV RAM (`ctx=2048`), `177 KB` binary |
| **v4.1** | `MADV_NORMAL` active LRU retention fix + 4-token tiled `Q4_0` prefill + `<tools>` schema + Qwen3 `user`-role tool response + 6.8× denser pre-digests | Eliminated low-RAM thrashing (`7.24 t/s`), **`+35–49%` `Q4_0` prefill vs `llama.cpp`**, `Qwen3` eval `50% → 100%` |
| **v4.2** | `tokenizer.ggml.pre`-aware multi-digit grouping (`lfm2` `\p{N}{1,3}` vs `qwen2` `\p{N}`) | **100% exact multi-digit parity**, all 3 models hit **`12/12 (100%)`** on real-world agentic evals! |

---

## 4. Extended 4-Architecture GGUF Expansion (`v4.3` — `189 KB` Binary)

Adding **`qwen2`** (`Qwen2.5` with Q/K/V biases) and **`llama`** (`Llama-3.2-1B` with paired RoPE + `<|start_header_id|>` header template & `SmolLM2-1.7B` with `smollm` `\p{N}` pre-tokenizer) increased `build/katsya` by just **`+8 KB`** (`181 KB → 189 KB`), with auto-enabled `Q8_0` KV cache across all dense families.

### 7-Model Real-World Fleet Leaderboard (ThinkPad E430, `i5-2520M`, `5.6 GiB` RAM)

| Rank | Model | Arch / Params | Engine | `T1` Log Triage | `T2` Sec Audit | `T3` Bilingual JSON | `T4` Restraint | **Score** | Peak RSS (`ctx=1024`) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`Qwen3-1.7B-Q4_K_M`** | `qwen3` (1.72B) | **`katsya`** | **PASS** (`54.9s`) | **PASS** (`70.3s`) | **PASS** (`26.2s`) | **PASS** (`33.6s`) | **4/4 (100%)** | `1,119.1 MiB` (`q8_0`) |
| 1 | **`LFM3-VL-2B-Q4_0`** | `lfm3` (1.73B) | **`katsya`** | **PASS** (`63.8s`) | **PASS** (`83.4s`) | **PASS** (`29.4s`) | **PASS** (`38.1s`) | **4/4 (100%)** | `1,019.5 MiB` (`f16`) |
| 1 | **`LFM3-1.7B-Q4_K_M`** | `lfm3` (1.73B) | **`katsya`** | **PASS** (`77.3s`) | **PASS** (`79.2s`) | **PASS** (`28.9s`) | **PASS** (`32.5s`) | **4/4 (100%)** | `1,067.4 MiB` (`f16`) |
| 4 | **`Qwen2.5-1.5B-Q4_K_M`** | `qwen2` (1.54B) | **`katsya`** | FAIL *(sandbox blocked `/var/log/`)* | **PASS** (`95.0s`) | **PASS** (`33.7s`) | **PASS** (`38.7s`) | **3/4 (75%)** | **`939.6 MiB`** (`-79.7 MiB` vs `llama.cpp`) |
| 5 | **`Llama-3.2-1B-Q4_K_M`** | `llama` (1.24B) | **`katsya`** | **PASS** (`52.8s`) | FAIL *(omitted line #s)* | **PASS** (`19.4s`) | FAIL *(invented `net`)* | **2/4 (50%)** | **`790.6 MiB`** (`-61.2 MiB` vs `llama.cpp`) |
| 6 | **`SmolLM2-1.7B-Q4_K_M`** | `llama` (1.71B) | **`katsya`** | FAIL *(5× loop-breaker)* | **PASS** (`132.2s`) | **PASS** (`34.7s`) | FAIL *(over-called tool)* | **2/4 (50%)** | `1,025.4 MiB` (`q8_0` MHA) |
| 7 | **`Cactus Needle-3`** *(1× & 3×)* | `needle` (121M) | `libcactus` | FAIL | FAIL | FAIL (`None`) | FAIL | **0/4 (0%)** | `432.0 MiB` |

---

## 5. Verification & Memory Safety Matrix

| Verification Suite | Scope | Status |
| :--- | :--- | :---: |
| **`test_fp16_lut` + `test_q8_kv_kernels`** | FP16 LUT + SSSE3 `Q8_0 × Q8_0` dot & SSE4.1 AXPY (`max_err=0.00237`) | **PASS** |
| **`test_q4_K` / `test_q6_K` / `test_q4_0`** | 1-row, 2-row, & 4-token batched kernels on real LFM3 & LFM3-VL GGUF weights | **PASS** |
| **`test_tokenizer_parity` (LFM3 + Qwen3)** | 100% exact match vs `llama-tokenize` incl. ChatML, `<think>`, and multi-digit `\p{N}{1,3}` (`203.0.113.77`, `CWE-798`) vs `\p{N}` | **PASS** |
| **`test_qwen3_arch_and_parity`** | Qwen3 28-layer load + exact top-1 greedy parity between `FP16` and `Q8_0` KV cache | **PASS** |
| **`test_tool_parser` + Reliability Suite** | Dual-format parser, markdown-fence stripping, bare-JSON fallback, `--json` validator, `--readonly` guard, `sys_diag`, `bash` exit code | **PASS** |
| **Real-World Agentic Suite (`eval_round3.json`)** | 4 real-world tasks × 3 local models (12 end-to-end runs) | **PASS (12/12 = 100%)** |
| **ASan + UBSan (`make debug`)** | Full `test_unit` under `-fsanitize=address,undefined` | **PASS (0 errors, 0 leaks)** |
| **Live `pi` CLI v1.10.0 SSE Integration** | `pi` ↔ `katsya serve` with Bearer auth, streaming deltas, `usage` | **PASS** |
