# Architecture Specification — `katsya`

## 1. Design Philosophy

`katsya` is a purpose-built, zero-dependency **C11 multi-architecture LLM inference engine and agentic harness** engineered specifically for **≤2B edge models (`LFM3` Tri-Hybrid and `Qwen3` Dense GQA)** on resource-constrained x86_64 hardware (specifically tuned for legacy Intel Sandy Bridge / non-AVX2 CPUs and low-RAM systems such as 4–8 GiB laptops).

Where general-purpose runtimes like `llama.cpp` prioritize broad model coverage (100+ architectures, dynamic computation graphs, multi-backend plugin loading, 20+ MB of shared libraries), `katsya` trades generality for extreme efficiency:

| Engineering Dimension | General-Purpose Engine (`llama.cpp`) | Purpose-Built Engine (`katsya` v4.2) |
| :--- | :--- | :--- |
| **Execution Model** | Dynamic computation graph rebuilt per step (`ggml_cgraph`) | Static, compile-time fused LFM3 + Qwen3 forward pipeline (zero graph allocation) |
| **Binary Footprint** | `14.37 MB` core server/CPU libs (`58 MB` full install) | **`181 KB`** single ELF binary (`-lm -lpthread` only, **`79.4×` smaller**) |
| **Weight Storage** | `mmap` + backend buffer wrappers & graph scratch | Direct zero-copy `mmap(PROT_READ, MAP_PRIVATE)` with `MADV_NORMAL` (active LRU retention, zero drop-behind thrashing) |
| **Memory State** | Unified memory manager (~0.8–2.8 GB RSS) | LFM3: **`16.59 MB`** (`ctx=1024`); Qwen3 with auto **`Q8_0` KV cache**: **`60.95 MB`** (`ctx=1024`) / **`120.51 MB`** (`ctx=2048`, **-46.6% vs FP16**) |
| **Synchronization** | Generic threadpool barriers per graph node | Hybrid spin-wait atomic worker pool (zero mutex/syscall on hot path) |
| **Agentic Runtime** | External Node.js / Python harness + HTTP round-trip | Native C11 tiny-model agentic loop (9 POSIX + pre-digest tools, presets, `--json`, loop-breaker) **and** embedded OpenAI HTTP/SSE server |

---

## 2. LFM3 Tri-Hybrid Architecture (Exact Mathematical Specification)

`LFM3-1.7B` (`24` layers, `d_model = 2048`, `d_ff = 7680`, `n_vocab = 128,000`, tied `Q6_K` output embeddings) interleaves three distinct sequence-mixing mechanisms:

```
Input Token ID
   │
   ▼
[Token Embedding: Q6_K dequant -> FP32 (2048)]
   │
   ▼  (Repeated for il = 0 .. 23)
┌──────────────────────────────────────────────────────────────────────┐
│  h = RMSNorm(x, attn_norm[il], eps = 1e-5)                           │
│                                                                      │
│  ┌─────────────────────────┬──────────────────────────────────────┐  │
│  │ 13 ShortConv Layers     │ 11 GQA Attention Layers              │  │
│  │ (head_count_kv == 0)    │ (head_count_kv == 4, head_count=16)  │  │
│  │ Layers: 0,1,3,5,7,9,11, │  • 5 SWA (W=256, base=10k):          │  │
│  │  13,15,17,19,21,23      │    Layers 4, 8, 12, 16, 20           │  │
│  │                         │  • 6 Full Attn (base=1M + partial    │  │
│  │ BCx = W_in · h (6144)   │    RoPE via rope_freqs.weight):      │  │
│  │ B, C, X = split3(BCx)   │    Layers 2, 6, 10, 14, 18, 22       │  │
│  │ bx = B ⊙ X              │                                      │  │
│  │ conv = CausalConv1D_7   │  Q,K,V,Gate = FusedMatMul(h)         │  │
│  │   (state[6], bx, w[7])  │  Q = RMSNorm_head(Q); K = RMSNorm(K) │  │
│  │ y = C ⊙ conv            │  Q, K = RoPE_NeoX(Q, K, pos)         │  │
│  │ op = W_out · y          │  A = GQA(Q, K_cache, V_cache)        │  │
│  │                         │  A_h *= sigmoid(Gate_h)              │  │
│  │                         │  op = W_o · A                        │  │
│  └─────────────────────────┴──────────────────────────────────────┘  │
│                                                                      │
│  x = x + RMSNorm(op, post_attention_norm[il])   [Sandwich Norm #1]   │
│                                                                      │
│  h_ff = RMSNorm(x, ffn_norm[il])                                     │
│  act  = SiLU(W_gate · h_ff) ⊙ (W_up · h_ff)     [Fused Single Pass]  │
│  ff   = W_down · act                                                 │
│  x    = x + RMSNorm(ff, post_ffw_norm[il])      [Sandwich Norm #2]   │
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼
[Final RMSNorm(x, output_norm)] → [Tied LM Head: token_embd.weight (Q6_K) → 128,000 logits]
```

### Key Architectural Details Verified Against `llama.cpp` (`lfm3.cpp`)
1. **Partial NeoX RoPE on Global Attention:**
   - `rope_freqs.weight` (64 floats) contains `1.0` for frequency indices `0..31` and `1.0e30` for indices `32..63`.
   - Dividing `theta_extrap` by `rope_freqs[i]` zeroes out rotation angles on the upper half of each 128-dim head, yielding exact **50% partial NeoX RoPE** on the 6 global attention layers (`base = 1,000,000`).
   - The 5 sliding-window layers (`W = 256`) apply full NeoX RoPE with `base = 10,000` and no `rope_freqs` divisor.
2. **Head-Wise Output Attention Gate (`attn_gate`):**
   - `gate = sigmoid(W_gate · h)` projects `2048 → 16` (one scalar per Q head) from the pre-attention-normed activation `h`.
   - `katsya` folds `sigmoid(gate[hq])` directly into the softmax normalization factor `gate_scale = sigmoid(gb[hq]) / sum_e`, saving an extra memory pass over `2048` floats per attention layer.
3. **Sandwich Post-Normalization:**
   - Both `post_attention_norm` and `post_ffw_norm` are standard `F32` RMSNorm layers applied to sub-layer outputs before residual addition.
4. **Compact State Footprint & Native `Q8_0` KV Cache (Phase 2 — `Qwen3` Dense GQA Support):**
   - **LFM3 (24 layers):** 13 ShortConv (`0.61 MB` O(1)) + 5 SWA ring buffers (`2.50 MB` O(1)) + 6 Full Attention (`12.0 MB` FP16 at `ctx=1024`).
   - **Qwen3-1.7B (28 dense GQA layers, `16Q / 8KV`, `hd=128`, QK-RMSNorm, no `attn_gate`, tied `151,936 × 2048` `Q6_K` embeddings):**
     - `FP16` KV cache at `ctx=2048` requires `225.51 MB` state heap.
     - **`Q8_0` KV cache (`--kv-q8`, auto-ON for Qwen3)** stores 32-element `block_q8_0` (`34 B / 32 floats`), cutting `ctx=2048` state heap to **`120.51 MB` (-46.6% / -105 MB)** while using overflow-free SSSE3 `_mm_abs_epi8` / `_mm_sign_epi8` / `_mm_maddubs_epi16` dot products + SSE4.1 `lfm3_vec_axpy_q8_0` accumulation — accelerating Qwen3 by `+10%` to `+21%` with exact top-1 greedy parity!
5. **Pre-Tokenizer Dialect Adaptation (`src/lfm3_tokenizer.c`):**
   - Reads `tokenizer.ggml.pre` from GGUF metadata: sets `\p{N}{1,3}` (3-digit grouping) for `lfm2`/`llama3` and `\p{N}` (single-digit) for `qwen2`, ensuring 100% exact token parity on multi-digit IPs, CWE IDs, and line numbers across both families.
6. **Linux Low-RAM VM Tuning (`src/lfm3_gguf.c`):**
   - Explicitly uses `MADV_NORMAL` rather than `MADV_SEQUENTIAL` (which triggers aggressive drop-behind page reclaim under 5.6 GiB RAM pressure during autoregressive loops) or `MADV_RANDOM` (which disables cold readahead).

---

## 3. Sandy Bridge Microarchitectural Optimizations (`i5-2520M`)

The target ThinkPad E430 CPU (`Intel Core i5-2520M`, 2C/4T, 32 KiB L1d/core, 256 KiB L2/core, 3 MiB L3) supports **SSSE3 / SSE4.1 / SSE4.2 + AVX1 (256-bit float)**, but lacks **AVX2 (256-bit int)**, **FMA3**, and **F16C**.

`katsya` targets this exact ISA profile with six key optimizations:

1. **256 KB FP16→FP32 Lookup Table (`g_fp16_to_fp32_lut[65536]`):**
   - Without hardware `F16C` (`_mm_cvtph_ps`), software bit-manipulation FP16 decoding takes ~15 instructions per scale/KV element.
   - Precomputing all 65,536 IEEE-754 half-precision values once at startup (`<1 ms`) converts every FP16 decode into a single cached table load.
2. **Unsigned-Weight SSSE3 Integer MAC (`_mm_maddubs_epi16`) Without Sign-Flips:**
   - **`Q4_K × Q8_K`:** Branchless 32-bit bitwise scale/min unpacking (`kmask1/2/3`) + vectorized min-term dot via `_mm_hadd_epi16` and `_mm_cvtepu8_epi16` + 2-row unrolled GEMV reusing loaded `Q8_K` activations across two weight rows.
   - **`Q6_K × Q8_K`:** Exploits the algebraic identity $\sum (q_u - 32) y_s = \sum q_u y_s - 32 \sum y_s$. Because $q_u \in [0, 63]$ and $y_s \in [-127, 127]$, two adjacent products sum to at most $2 \times 63 \times 127 = 16,002 < 32,767$ (`INT16_MAX`), so `_mm_maddubs_epi16` never overflows! All 16 scale groups accumulate into a single `__m128i acc32` vector with **1 horizontal reduction per 256 weights** (16× fewer reductions than naive implementations) and vectorized `bsums` bias correction.
   - **`Q4_0 × Q8_0_fast`:** Precomputes `sum_qs` and stores `float d` inside runtime activation blocks (`block_q8_0_fast`), applying $\sum (q_u - 8) y_s = \sum q_u y_s - 8 \sum y_s$. This eliminates all `_mm_sub_epi8` and `_mm_sign_epi8` instructions, cutting `Q4_0` from 14 to **6 SIMD instructions per 32 weights**.
3. **Register-Tiled Batched Prefill Microkernels:**
   - Processes multi-token prefill in 4-token register tiles (`a0..a3` in XMM registers) while unpacking weight nibbles once per superblock, eliminating XMM stack spills on 16-register x86_64 and amortizing DRAM weight bandwidth across batched prompt tokens.
4. **Operator Fusion & Barrier Reduction:**
   - **Fused `Q + K + V + AttnGate`** in a single worker-pool dispatch (eliminates 33 thread barriers per token).
   - **Fused `FFN Gate + Up + SiLU`** in a single worker-pool dispatch (reuses quantized `h_ff` in L1 and avoids materializing separate `gate` and `up` tensors in L3).
   - **Last-layer prefill short-circuit:** Skips FFN computation for non-final tokens in the last layer during prompt prefill (`il == n_layer - 1`).
5. **Lock-Free Hot-Path Pthread Pool (`lfm3_pool.c`):**
   - Tracks `sleeping_count` atomically; during active generation, worker threads stay hot in a short `_mm_pause()` spin window so consecutive matmuls execute with **zero mutex locks and zero kernel futex syscalls**.
6. **Software Prefetching (`_mm_prefetch`):**
   - Prefetches weight rows 4 rows ahead during streaming GEMV (notably accelerating the 215 MB `Q6_K` tied `lm_head` scan).

---

## 4. Module Map

| Module | File | Responsibility |
| :--- | :--- | :--- |
| **GGUF Loader** | `src/lfm3_gguf.c` | Zero-copy `mmap` GGUF v2/v3 parser with O(1) FNV-1a KV & tensor lookup |
| **SIMD Quant Kernels** | `src/lfm3_quant.c` | FP16 LUT, AVX1/SSE4.1 activation quantizers, Q4_K/Q6_K/Q4_0 1-row, 2-row & batched kernels |
| **Thread Pool** | `src/lfm3_pool.c` | Atomic generation-barrier POSIX `pthread` pool with hybrid spin/condvar wait |
| **Tokenizer** | `src/lfm3_tokenizer.c` | Exact GPT-2 byte-level BPE encoder/decoder + special-token longest-match scanner |
| **Model Engine** | `src/lfm3_model.c` | LFM3 Tri-Hybrid forward pass, ShortConv + SWA/Full KV cache, prefix cache reuse |
| **Sampler** | `src/lfm3_sampler.c` | Greedy argmax, temperature, top-k, top-p, min-p, repetition penalty, xorshift64* |
| **Agentic Harness** | `src/lfm3_agent.c` | Pi-inspired REPL/one-shot loop, dual-format tool parser, 5 native POSIX C tools, `--safe` gate |
| **HTTP Server** | `src/lfm3_server.c` | Zero-dependency POSIX TCP OpenAI-compatible server (`/v1/chat/completions`, SSE, Bearer auth) |
| **CLI Entrypoint** | `src/main.c` | Unified binary: `inspect`, `run`, `chat`, `agent`, `serve`, `bench` |
