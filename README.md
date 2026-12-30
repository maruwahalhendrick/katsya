# `katsya` — Embeddable Pure-C11 Zero-Dependency Tiny-LLM (`<=2B`) Runtime

`katsya` (`v4.4`) is an embeddable, zero-dependency **C11 multi-architecture GGUF inference library (`libkatsya.a` + `include/katsya.h`)**, standalone inference CLI & OpenAI HTTP/SSE server (**`katsya`**, `~151 KB` ELF, `-lm -lpthread` only), and separate companion micro-agent (**`katsya-agent`**) engineered for **legacy / constrained CPU hardware** (e.g., 2011 Intel Sandy Bridge laptops with **no AVX2/FMA/F16C** and **4–8 GiB RAM**).

---

## Honest Engineering Positioning (Wins & Trade-Offs vs `llama.cpp b12606`)

`katsya` is **not** a general-purpose `llama.cpp` replacement (it does not target CUDA/Metal/Vulkan, 80+ architectures, or 70B+ models). Its design trades breadth for **radical simplicity, embeddability, and low-RAM determinism** on `<=2B` models:

| Metric (`ThinkPad E430`, `i5-2520M`, `ctx=1024`, `t=2`) | `katsya` | `llama.cpp b12606` | Honest Verdict |
| :--- | :---: | :---: | :--- |
| **Engine Binary Footprint** | **`151 KB`** (`katsya` pure engine) / **`189 KB`** (v4.3 unified) | `14.37 MB` core server libs | **`katsya` wins (~95x smaller)** |
| **External Dependencies** | **`libc` + `libm` + `libpthread` only** | CMake + shared `libggml`/`libllama` | **`katsya` wins (zero deps)** |
| **LFM3-VL-2B `Q4_0` Prefill (`pp128`)** | **`8.84 t/s`** (`t=2`), **`10.11 t/s`** (`t=4`) | `6.55 t/s` (`t=2`), `6.78 t/s` (`t=4`) | **`katsya` wins (+35.0% to +49.1%)** |
| **LFM3-1.7B `Q4_K_M` (`pp128` / `tg64`)** | **`14.86`** / `5.41 t/s` | `13.41` / **`5.58 t/s`** | **Mixed:** `katsya` +10.8% prefill, `llama.cpp` +3.1% decode |
| **Qwen3-1.7B `Q4_K_M` `q8_0` (`pp128` / `tg64`)** | `11.95` / `4.82 t/s` | **`13.14`** / **`4.97 t/s`** | **`llama.cpp` wins** (-9.1% prefill, -3.0% decode) |
| **Peak RSS (`LFM3-1.7B` / `Qwen3-1.7B q8_0`)** | **`1,067.4`** / **`1,119.1 MiB`** | `1,133.3` / `1,142.7 MiB` | **`katsya` saves 65.9 MiB (LFM3) / 23.6 MiB (Qwen3)** |
| **Qwen3 `Q8_0` vs `FP16` KV Heap (`ctx=2048`)** | **`120.51 MB`** vs `225.51 MB` (`-46.6%`) | Also supports `-ctk q8_0 -ctv q8_0` | **Self-comparison** (auto-enabled in `katsya` for dense GQA) |
| **AVX2 / ARM64 NEON Kernels** | SSSE3/SSE4.1 + AVX1 float (scalar fallback on ARM64) | Full AVX2/AVX-512/NEON/GPU | **`llama.cpp` wins on modern CPUs** |

---

## Clean Unix Architecture (`v4.4`)

- **Core Library (`build/libkatsya.a` + `include/katsya.h` + `katsya.pc`):**
  - Opaque C11 ABI (`KATSYA_ABI_VERSION 1`) with **zero agent or HTTP code linked in**.
  - **4 GGUF Architectures:** `lfm3` Tri-Hybrid (`ShortConv L=7` + `SWA W=256` + Global Partial-RoPE), `qwen3` Dense GQA + QK-Norm, `qwen2` Dense GQA + Q/K/V biases, and `llama` (`Llama-3.2` / `SmolLM2`).
  - **Memory-Safe & Concurrency-Hardened:** Overflow-safe GGUF bounds checks (full tensor payload validation + header caps), Dekker `memory_order_seq_cst` thread-pool wake/sleep protocol (verified under **TSan** + **ASan/UBSan**), and `tokenizer.ggml.pre` multi-digit parity (`\p{N}{1,3}` vs `\p{N}`).
- **Engine CLI & Server (`build/katsya`, `~151 KB`):**
  - Subcommands: `inspect`, `run`, `bench`, `serve`.
  - Non-blocking `/health` & `/v1/models` during active inference, opt-in `--cors-origin` (disabled by default), Bearer auth, chunked transfer, and OpenAI SSE streaming.
- **Companion Micro-Agent (`build/katsya-agent`):**
  - Separated from the core engine; provides `chat` and `agent` (`--preset triage|sec-audit|code-fix|extract|general`, `--readonly`, `--safe`, `--json`, deterministic C pre-digest tools `log_triage`, `sec_audit`, `sys_diag`, and `realpath()` workdir containment).

---

## Quick Start

### 1. Build, Install & Run Hermetic Unit Tests (Works Offline on Any Machine)
```bash
# Portable default build (-march=x86-64-v2 on x86_64; zero SIGILL risk)
make all test

# Optional: optimize for local CPU (enables AVX1 256-bit float on Sandy Bridge)
make clean && make NATIVE=1 all test

# Sanitizers (ASan + UBSan and ThreadSanitizer)
make debug
make tsan

# Standard GNU/Linux packaging install (supports PREFIX & DESTDIR)
make PREFIX=/usr/local DESTDIR=/tmp/stage install
```

### 2. Optional Real-Model Parity Tests (Bring Your Own Local GGUFs)
```bash
KATSYA_MODEL_DIR=/path/to/models make test-models
```

### 3. Run Inference, Benchmark, or OpenAI-Compatible Server
```bash
./build/katsya inspect -m /path/to/model.gguf
./build/katsya run     -m /path/to/model.gguf -t 2 -p "Explain TCP port 443 in one sentence."
./build/katsya bench   -m /path/to/model.gguf -t 2 -c 2048 --kv-q8
./build/katsya serve   -m /path/to/model.gguf -t 2 -c 2048 --host 127.0.0.1 --port 8081 --api-key sk-local
```

### 4. Companion Tiny-Model Agent Workflows (`katsya-agent`)
```bash
# Read-only log triage
./build/katsya-agent agent -m /path/to/model.gguf \
  -t 2 -c 1536 --temp 0 --preset triage --readonly --workdir tests/fixtures \
  --print "Triage prod_incident.log. Identify the SSH brute-force attacker IP, HTTP 502 root cause, and one fix."

# Read-only defensive security audit
./build/katsya-agent agent -m /path/to/model.gguf \
  -t 2 -c 1536 --temp 0 --preset sec-audit --readonly --workdir tests/fixtures \
  --print "Run a defensive security audit on vuln_app.py."

# Strict JSON extraction with auto-retry
./build/katsya-agent agent -m /path/to/model.gguf \
  -t 2 -c 1536 --temp 0 --preset extract --json \
  --print "Extract JSON {service, severity, root_cause, action_items}: payment-api CRITICAL Redis OOM..."
```

### 5. Embed `libkatsya` in Your Own C11 Project
```c
#include <katsya.h>
#include <stdio.h>

static int on_tok(const char *s, size_t n, void *ud) {
    (void)ud;
    fwrite(s, 1, n, stdout);
    return 0;
}

int main(void) {
    katsya_model_t *m = katsya_model_open("model.gguf");
    katsya_ctx_t   *c = katsya_ctx_create(m, 1024, 2, -1);
    katsya_gen_params_t p = katsya_default_params();
    katsya_generate(c, "Hello from libkatsya!", &p, on_tok, NULL);
    katsya_ctx_destroy(c);
    katsya_model_close(m);
    return 0;
}
```
```bash
cc -std=c11 app.c $(pkg-config --cflags --libs katsya) -o app
```

---

## Documentation & License

- [License (MIT)](LICENSE)
- [Architecture & SIMD Engineering (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [Agentic Harness & Server Guide (`docs/AGENTIC_HARNESS.md`)](docs/AGENTIC_HARNESS.md)
- [Benchmark Report vs `llama.cpp` (`docs/BENCHMARK_REPORT.md`)](docs/BENCHMARK_REPORT.md)
- [Recursive Real-World Evaluation Report (`docs/RECURSIVE_EVAL_REPORT.md`)](docs/RECURSIVE_EVAL_REPORT.md)
- [Product Strategy, Scalability & Novelty Analysis (`docs/PRODUCT_STRATEGY_AND_NOVELTY.md`)](docs/PRODUCT_STRATEGY_AND_NOVELTY.md)
- [Empirical Cactus Needle-3 vs `katsya` + `LFM3-1.7B` Report (`docs/NEEDLE3_VS_LFM3_REPORT.md`)](docs/NEEDLE3_VS_LFM3_REPORT.md)
- [Interactive Storybook HTML Dashboard (`visual_report.html`)](visual_report.html)
