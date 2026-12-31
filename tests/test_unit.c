#include "katsya.h"
#include "lfm3_gguf.h"
#include "lfm3_lora.h"
#include "lfm3_quant.h"
#include "lfm3_pool.h"
#include "lfm3_tokenizer.h"
#include "lfm3_model.h"
#include "lfm3_json.h"
#include "lfm3_agent.h"

#include <assert.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ==================== Synthetic GGUF v3 Writer (Hermetic Fixture) ==================== */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} buf_t;

static void buf_put(buf_t *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 4096;
        while (nc < b->len + n) nc *= 2;
        b->buf = (uint8_t *)realloc(b->buf, nc);
        assert(b->buf != NULL);
        b->cap = nc;
    }
    memcpy(b->buf + b->len, src, n);
    b->len += n;
}

static void buf_u32(buf_t *b, uint32_t v) { buf_put(b, &v, 4); }
static void buf_u64(buf_t *b, uint64_t v) { buf_put(b, &v, 8); }
static void buf_f32(buf_t *b, float v)    { buf_put(b, &v, 4); }
static void buf_str(buf_t *b, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    buf_u64(b, l);
    buf_put(b, s, (size_t)l);
}
static void buf_kv_str(buf_t *b, const char *k, const char *v) {
    buf_str(b, k); buf_u32(b, GGUF_TYPE_STRING); buf_str(b, v);
}
static void buf_kv_u32(buf_t *b, const char *k, uint32_t v) {
    buf_str(b, k); buf_u32(b, GGUF_TYPE_UINT32); buf_u32(b, v);
}
static void buf_kv_f32(buf_t *b, const char *k, float v) {
    buf_str(b, k); buf_u32(b, GGUF_TYPE_FLOAT32); buf_f32(b, v);
}
static void buf_pad(buf_t *b, size_t align) {
    while (b->len % align != 0) { uint8_t z = 0; buf_put(b, &z, 1); }
}

static void write_file_bytes(const char *path, const uint8_t *data, size_t len) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(data, 1, len, f) == len);
    fclose(f);
}

/* Build a complete, valid ~180 KB Qwen3 GGUF v3 mini-model (2 layers, embd=64, ff=128, vocab=32) */
static void build_synthetic_qwen3_gguf(const char *path) {
    const uint32_t N_LAYER = 2;
    const uint32_t N_EMBD  = 64;
    const uint32_t N_FF    = 128;
    const uint32_t N_HEAD  = 2;
    const uint32_t N_KV    = 1;
    const uint32_t HD      = 32;
    const uint32_t VOCAB   = 32;

    /* 26 ASCII single-char tokens + 6 special tokens = 32 tokens */
    static const char *tokens[32] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", " ",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j",
        "k", "l", "m", "n", "o", "p", "q", "r", "s", "t",
        "u", "v", "w", "x", "y", "z"
    };

    typedef struct { const char *name; uint32_t nd; uint64_t d0, d1; size_t off; size_t nbytes; } tspec_t;
    tspec_t specs[64];
    int nt = 0;
    size_t cur_off = 0;
    #define ADD_T(nm, ndim, x0, x1) do { \
        size_t nb = (size_t)(x0) * (size_t)((ndim) > 1 ? (x1) : 1) * 4; \
        specs[nt++] = (tspec_t){ (nm), (ndim), (x0), (x1), cur_off, nb }; \
        cur_off = (cur_off + nb + 31) & ~(size_t)31; \
    } while (0)

    ADD_T("token_embd.weight",  2, N_EMBD, VOCAB);
    ADD_T("output_norm.weight", 1, N_EMBD, 1);

    char tnames[2][12][64];
    for (uint32_t il = 0; il < N_LAYER; il++) {
        snprintf(tnames[il][0],  64, "blk.%u.attn_norm.weight", il);   ADD_T(tnames[il][0],  1, N_EMBD, 1);
        snprintf(tnames[il][1],  64, "blk.%u.attn_q.weight", il);      ADD_T(tnames[il][1],  2, N_EMBD, N_HEAD * HD);
        snprintf(tnames[il][2],  64, "blk.%u.attn_k.weight", il);      ADD_T(tnames[il][2],  2, N_EMBD, N_KV * HD);
        snprintf(tnames[il][3],  64, "blk.%u.attn_v.weight", il);      ADD_T(tnames[il][3],  2, N_EMBD, N_KV * HD);
        snprintf(tnames[il][4],  64, "blk.%u.attn_output.weight", il); ADD_T(tnames[il][4],  2, N_HEAD * HD, N_EMBD);
        snprintf(tnames[il][5],  64, "blk.%u.attn_q_norm.weight", il); ADD_T(tnames[il][5],  1, HD, 1);
        snprintf(tnames[il][6],  64, "blk.%u.attn_k_norm.weight", il); ADD_T(tnames[il][6],  1, HD, 1);
        snprintf(tnames[il][7],  64, "blk.%u.ffn_norm.weight", il);    ADD_T(tnames[il][7],  1, N_EMBD, 1);
        snprintf(tnames[il][8],  64, "blk.%u.ffn_gate.weight", il);    ADD_T(tnames[il][8],  2, N_EMBD, N_FF);
        snprintf(tnames[il][9],  64, "blk.%u.ffn_up.weight", il);      ADD_T(tnames[il][9],  2, N_EMBD, N_FF);
        snprintf(tnames[il][10], 64, "blk.%u.ffn_down.weight", il);    ADD_T(tnames[il][10], 2, N_FF, N_EMBD);
    }
    #undef ADD_T

    buf_t b = {0};
    buf_put(&b, "GGUF", 4);
    buf_u32(&b, 3);
    buf_u64(&b, (uint64_t)nt);
    buf_u64(&b, 14); /* n_kv */

    buf_kv_str(&b, "general.architecture", "qwen3");
    buf_kv_u32(&b, "qwen3.block_count", N_LAYER);
    buf_kv_u32(&b, "qwen3.embedding_length", N_EMBD);
    buf_kv_u32(&b, "qwen3.feed_forward_length", N_FF);
    buf_kv_u32(&b, "qwen3.attention.head_count", N_HEAD);
    buf_kv_u32(&b, "qwen3.attention.head_count_kv", N_KV);
    buf_kv_u32(&b, "qwen3.attention.key_length", HD);
    buf_kv_u32(&b, "qwen3.context_length", 256);
    buf_kv_f32(&b, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    buf_kv_f32(&b, "qwen3.rope.freq_base", 1000000.0f);
    buf_kv_str(&b, "tokenizer.ggml.pre", "qwen2");
    buf_kv_u32(&b, "tokenizer.ggml.eos_token_id", 0);

    /* tokenizer.ggml.tokens array */
    buf_str(&b, "tokenizer.ggml.tokens");
    buf_u32(&b, GGUF_TYPE_ARRAY);
    buf_u32(&b, GGUF_TYPE_STRING);
    buf_u64(&b, VOCAB);
    for (uint32_t i = 0; i < VOCAB; i++) buf_str(&b, tokens[i]);

    /* tokenizer.ggml.token_type array (1=normal, 3=control) */
    buf_str(&b, "tokenizer.ggml.token_type");
    buf_u32(&b, GGUF_TYPE_ARRAY);
    buf_u32(&b, GGUF_TYPE_INT32);
    buf_u64(&b, VOCAB);
    for (uint32_t i = 0; i < VOCAB; i++) buf_u32(&b, i < 5 ? 3u : 1u);

    /* Tensor table */
    for (int i = 0; i < nt; i++) {
        buf_str(&b, specs[i].name);
        buf_u32(&b, specs[i].nd);
        buf_u64(&b, specs[i].d0);
        if (specs[i].nd > 1) buf_u64(&b, specs[i].d1);
        buf_u32(&b, GGML_TYPE_F32);
        buf_u64(&b, specs[i].off);
    }

    buf_pad(&b, 32);
    uint8_t *payload = (uint8_t *)calloc(1, cur_off);
    assert(payload != NULL);
    for (int i = 0; i < nt; i++) {
        float *fp = (float *)(payload + specs[i].off);
        size_t n_el = specs[i].nbytes / 4;
        bool is_norm = (strstr(specs[i].name, "norm") != NULL);
        for (size_t k = 0; k < n_el; k++) {
            fp[k] = is_norm ? 1.0f : (sinf((float)(i * 31 + k) * 0.13f) * 0.08f);
        }
    }
    buf_put(&b, payload, cur_off);
    free(payload);

    write_file_bytes(path, b.buf, b.len);
    free(b.buf);
}

/* ==================== Unit Tests ==================== */

static void test_fp16_lut(void) {
    lfm3_quant_init();
    float vals[] = { 0.0f, 1.0f, -1.0f, 0.5f, -3.25f, 123.5f, 0.0001220703125f };
    for (size_t i = 0; i < sizeof(vals)/sizeof(vals[0]); i++) {
        ggml_fp16_t h = lfm3_fp32_to_fp16(vals[i]);
        float r = lfm3_fp16_to_fp32(h);
        assert(fabsf(r - vals[i]) <= fabsf(vals[i]) * 1e-3f + 1e-5f);
    }
    printf("[PASS] test_fp16_lut\n");
}

static void test_q8_kv_kernels(void) {
    float a[128], b[128], out_q8[128] = {0}, out_ref[128] = {0};
    for (int i = 0; i < 128; i++) {
        a[i] = sinf((float)i * 0.17f) * 2.3f;
        b[i] = cosf((float)i * 0.23f) * 1.7f;
    }
    block_q8_0 qa[4], qb[4];
    lfm3_quantize_q8_0_kv(a, qa, 128);
    lfm3_quantize_q8_0_kv(b, qb, 128);
    float ref_dot = lfm3_vec_dot_f32(128, a, b);
    float got_dot = lfm3_vec_dot_q8_0_q8_0(128, qa, qb);
    assert(fabsf(got_dot - ref_dot) < 0.25f);

    lfm3_vec_axpy_q8_0(128, 0.35f, qb, out_q8);
    for (int i = 0; i < 128; i++) out_ref[i] += 0.35f * b[i];
    float max_err = 0.0f;
    for (int i = 0; i < 128; i++) {
        float e = fabsf(out_q8[i] - out_ref[i]);
        if (e > max_err) max_err = e;
    }
    assert(max_err < 0.02f);
    printf("[PASS] test_q8_kv_kernels (dot ref=%.4f got=%.4f, axpy max_err=%.5f)\n",
           ref_dot, got_dot, max_err);
}

static void test_quant_kernels_synthetic(void) {
    const int K = 512; /* 2 superblocks of 256, 16 blocks of 32 */
    float act[512], row0[512], row1[512];
    for (int i = 0; i < K; i++) act[i] = sinf((float)i * 0.071f) * 0.8f;

    block_q8_K aq8k[2];
    lfm3_quantize_row_q8_K(act, aq8k, K);
    block_q8_K acts4[8];
    for (int t = 0; t < 4; t++) memcpy(acts4 + t * 2, aq8k, sizeof(aq8k));

    /* Synthetic Q4_K blocks */
    block_q4_K q4k_rows[2][2];
    for (int r = 0; r < 2; r++) {
        for (int blk = 0; blk < 2; blk++) {
            q4k_rows[r][blk].d    = lfm3_fp32_to_fp16(0.03f * (float)(r + 1));
            q4k_rows[r][blk].dmin = lfm3_fp32_to_fp16(0.015f * (float)(blk + 1));
            for (int i = 0; i < 12; i++) q4k_rows[r][blk].scales[i] = (uint8_t)((i * 19 + r * 7 + blk * 3) & 0xFF);
            for (int i = 0; i < 128; i++) q4k_rows[r][blk].qs[i] = (uint8_t)((i * 37 + r * 13 + blk * 5) & 0xFF);
        }
    }
    lfm3_dequantize_row(GGML_TYPE_Q4_K, q4k_rows[0], row0, K);
    lfm3_dequantize_row(GGML_TYPE_Q4_K, q4k_rows[1], row1, K);
    float ref0 = lfm3_vec_dot_f32(K, row0, act);
    float ref1 = lfm3_vec_dot_f32(K, row1, act);
    float got0 = lfm3_vec_dot_q4_K_q8_K(K, q4k_rows[0], aq8k);
    float g20 = 0.0f, g21 = 0.0f, bout[4] = {0};
    lfm3_vec_dot_q4_K_q8_K_2row(K, q4k_rows[0], q4k_rows[1], aq8k, &g20, &g21);
    lfm3_vec_dot_q4_K_q8_K_batch(K, q4k_rows[0], acts4, 2, 4, bout);
    assert(fabsf(got0 - ref0) < fabsf(ref0) * 0.015f + 0.05f);
    assert(fabsf(g20 - got0) < 1e-5f);
    assert(fabsf(g21 - ref1) < fabsf(ref1) * 0.015f + 0.05f);
    for (int t = 0; t < 4; t++) assert(fabsf(bout[t] - got0) < 1e-5f);

    /* Synthetic Q6_K blocks */
    block_q6_K q6k_rows[2][2];
    for (int r = 0; r < 2; r++) {
        for (int blk = 0; blk < 2; blk++) {
            q6k_rows[r][blk].d = lfm3_fp32_to_fp16(0.02f * (float)(r + 1));
            for (int i = 0; i < 16; i++)  q6k_rows[r][blk].scales[i] = (int8_t)((i % 7) - 3 + r);
            for (int i = 0; i < 128; i++) q6k_rows[r][blk].ql[i] = (uint8_t)((i * 29 + r * 11) & 0xFF);
            for (int i = 0; i < 64; i++)  q6k_rows[r][blk].qh[i] = (uint8_t)((i * 17 + blk * 9) & 0xFF);
        }
    }
    lfm3_dequantize_row(GGML_TYPE_Q6_K, q6k_rows[0], row0, K);
    lfm3_dequantize_row(GGML_TYPE_Q6_K, q6k_rows[1], row1, K);
    ref0 = lfm3_vec_dot_f32(K, row0, act);
    ref1 = lfm3_vec_dot_f32(K, row1, act);
    got0 = lfm3_vec_dot_q6_K_q8_K(K, q6k_rows[0], aq8k);
    lfm3_vec_dot_q6_K_q8_K_2row(K, q6k_rows[0], q6k_rows[1], aq8k, &g20, &g21);
    lfm3_vec_dot_q6_K_q8_K_batch(K, q6k_rows[0], acts4, 2, 4, bout);
    assert(fabsf(got0 - ref0) < fabsf(ref0) * 0.015f + 0.05f);
    assert(fabsf(g20 - got0) < 1e-5f);
    assert(fabsf(g21 - ref1) < fabsf(ref1) * 0.015f + 0.05f);
    for (int t = 0; t < 4; t++) assert(fabsf(bout[t] - got0) < 1e-5f);

    /* Synthetic Q4_0 blocks (incl. 4-token register-tiled batch kernel) */
    block_q8_0_fast aq80[16], aq80_4[64];
    lfm3_quantize_row_q8_0(act, aq80, K);
    for (int t = 0; t < 4; t++) memcpy(aq80_4 + t * 16, aq80, sizeof(aq80));
    block_q4_0 q40_rows[2][16];
    for (int r = 0; r < 2; r++) {
        for (int blk = 0; blk < 16; blk++) {
            q40_rows[r][blk].d = lfm3_fp32_to_fp16(0.04f * (float)(r + 1));
            for (int i = 0; i < 16; i++) q40_rows[r][blk].qs[i] = (uint8_t)((i * 23 + blk * 7 + r * 5) & 0xFF);
        }
    }
    lfm3_dequantize_row(GGML_TYPE_Q4_0, q40_rows[0], row0, K);
    lfm3_dequantize_row(GGML_TYPE_Q4_0, q40_rows[1], row1, K);
    ref0 = lfm3_vec_dot_f32(K, row0, act);
    ref1 = lfm3_vec_dot_f32(K, row1, act);
    got0 = lfm3_vec_dot_q4_0_q8_0(K, q40_rows[0], aq80);
    lfm3_vec_dot_q4_0_q8_0_2row(K, q40_rows[0], q40_rows[1], aq80, &g20, &g21);
    lfm3_vec_dot_q4_0_q8_0_batch(K, q40_rows[0], aq80_4, 16, 4, bout);
    assert(fabsf(got0 - ref0) < fabsf(ref0) * 0.015f + 0.05f);
    assert(fabsf(g20 - got0) < 1e-4f);
    assert(fabsf(g21 - ref1) < fabsf(ref1) * 0.015f + 0.05f);
    for (int t = 0; t < 4; t++) assert(fabsf(bout[t] - got0) < 1e-4f);

    printf("[PASS] test_quant_kernels_synthetic (Q4_K, Q6_K, Q4_0: 1-row, 2-row, 4-tok batch)\n");
}

static void test_gguf_adversarial_malformed(void) {
    const char *p = "/tmp/katsya_bad_gguf.bin";
    gguf_file_t g;

    /* Case 1: Integer overflow in rd_str (len = UINT64_MAX) */
    {
        buf_t b = {0};
        buf_put(&b, "GGUF", 4);
        buf_u32(&b, 3);
        buf_u64(&b, 0); /* n_tensors */
        buf_u64(&b, 1); /* n_kv */
        buf_u64(&b, UINT64_MAX); /* overflow attempt! */
        write_file_bytes(p, b.buf, b.len);
        free(b.buf);
        assert(gguf_open(&g, p) == -1);
    }

    /* Case 2: Absurd n_kv header count (OOM/DoS guard) */
    {
        buf_t b = {0};
        buf_put(&b, "GGUF", 4);
        buf_u32(&b, 3);
        buf_u64(&b, 0);
        buf_u64(&b, 0x0000FFFFFFFFFFFFULL);
        write_file_bytes(p, b.buf, b.len);
        free(b.buf);
        assert(gguf_open(&g, p) == -1);
    }

    /* Case 3: Truncated tensor payload (abs_off < file_size, but abs_off + tensor_bytes > file_size) */
    {
        buf_t b = {0};
        buf_put(&b, "GGUF", 4);
        buf_u32(&b, 3);
        buf_u64(&b, 1); /* n_tensors */
        buf_u64(&b, 0); /* n_kv */
        buf_str(&b, "bad.weight");
        buf_u32(&b, 2);
        buf_u64(&b, 256);
        buf_u64(&b, 256); /* needs 262,144 bytes */
        buf_u32(&b, GGML_TYPE_F32);
        buf_u64(&b, 0);
        buf_pad(&b, 32);
        uint8_t tiny[64] = {0}; /* only 64 bytes available -> must be rejected! */
        buf_put(&b, tiny, sizeof(tiny));
        write_file_bytes(p, b.buf, b.len);
        free(b.buf);
        assert(gguf_open(&g, p) == -1);
    }

    /* Case 4: Deeply nested GGUF array (>16 depth stack-overflow guard) */
    {
        buf_t b = {0};
        buf_put(&b, "GGUF", 4);
        buf_u32(&b, 3);
        buf_u64(&b, 0);
        buf_u64(&b, 1);
        buf_str(&b, "nest");
        buf_u32(&b, GGUF_TYPE_ARRAY);
        for (int d = 0; d < 24; d++) {
            buf_u32(&b, GGUF_TYPE_ARRAY);
            buf_u64(&b, 1);
        }
        buf_u32(&b, GGUF_TYPE_UINT32);
        buf_u64(&b, 1);
        buf_u32(&b, 42);
        write_file_bytes(p, b.buf, b.len);
        free(b.buf);
        assert(gguf_open(&g, p) == -1);
    }

    unlink(p);
    printf("[PASS] test_gguf_adversarial_malformed (overflow, OOM cap, truncated tensor, nested depth)\n");
}

static void pool_stress_fn(int tid, int n_threads, void *arg) {
    (void)n_threads;
    _Atomic int *sum = (_Atomic int *)arg;
    atomic_fetch_add_explicit(sum, tid + 1, memory_order_relaxed);
}

static void test_pool_concurrency_stress(void) {
    /* Force sleep/wake condvar path (spin=0) AND normal spin path */
    setenv("KATSYA_SPIN_ITERS", "0", 1);
    lfm3_pool_t *p0 = lfm3_pool_create(4);
    assert(p0 != NULL && lfm3_pool_num_threads(p0) == 4);
    _Atomic int sum = 0;
    for (int i = 0; i < 400; i++) lfm3_pool_run(p0, pool_stress_fn, &sum);
    assert(atomic_load(&sum) == 400 * (1 + 2 + 3 + 4));
    lfm3_pool_destroy(p0);

    setenv("KATSYA_SPIN_ITERS", "500", 1);
    lfm3_pool_t *p1 = lfm3_pool_create(4);
    assert(p1 != NULL);
    atomic_store(&sum, 0);
    for (int i = 0; i < 1000; i++) lfm3_pool_run(p1, pool_stress_fn, &sum);
    assert(atomic_load(&sum) == 1000 * 10);
    lfm3_pool_destroy(p1);
    unsetenv("KATSYA_SPIN_ITERS");

    printf("[PASS] test_pool_concurrency_stress (1400 multi-thread dispatches, sleep+spin)\n");
}

static int count_tok_cb(const char *bytes, size_t len, void *ud) {
    (void)bytes;
    int *total_bytes = (int *)ud;
    *total_bytes += (int)len;
    return 0;
}

static void test_synthetic_gguf_end_to_end(void) {
    const char *path = "/tmp/katsya_synth_qwen3.gguf";
    build_synthetic_qwen3_gguf(path);

    assert(katsya_abi_version() == KATSYA_ABI_VERSION);
    katsya_model_t *km = katsya_model_open(path);
    assert(km != NULL);
    assert(strcmp(katsya_model_arch(km), "qwen3") == 0);
    assert(katsya_model_n_layers(km) == 2);
    assert(katsya_model_n_embd(km) == 64);
    assert(katsya_model_vocab_size(km) == 32);

    /* Public tokenize/detokenize roundtrip */
    int32_t ids[32];
    int n = katsya_tokenize(km, "<|im_start|>abc<|im_end|>", 25, ids, 32, true);
    assert(n == 5 && ids[0] == 1 && ids[4] == 2);
    char *rt = katsya_detokenize(km, ids, n, false);
    assert(rt && strcmp(rt, "<|im_start|>abc<|im_end|>") == 0);
    free(rt);

    /* Public generate API with Q8_0 KV cache */
    katsya_ctx_t *kc = katsya_ctx_create(km, 64, 2, 1);
    assert(kc != NULL && katsya_ctx_state_bytes(kc) > 0);
    katsya_gen_params_t gp = katsya_default_params();
    gp.max_tokens = 6;
    gp.temperature = 0.0f;
    gp.raw_prompt = true;
    int total_bytes = 0;
    int n_gen = katsya_generate(kc, "abc", &gp, count_tok_cb, &total_bytes);
    assert(n_gen > 0);
    katsya_ctx_destroy(kc);
    katsya_model_close(km);

    /* Direct FP16 vs Q8_0 KV parity check on synthetic model */
    gguf_file_t g;
    assert(gguf_open(&g, path) == 0);
    lfm3_model_t m;
    assert(lfm3_model_load(&m, &g) == 0);
    lfm3_ctx_t c16, c8;
    assert(lfm3_ctx_init(&c16, &m, 64, 2, false) == 0);
    assert(lfm3_ctx_init(&c8,  &m, 64, 2, true)  == 0);
    assert(c8.state_bytes < c16.state_bytes);
    float *l16 = lfm3_forward_batch(&c16, &m, ids, n, true);
    float *l8  = lfm3_forward_batch(&c8,  &m, ids, n, true);
    int b16 = 0, b8 = 0;
    for (int i = 1; i < m.h.n_vocab; i++) {
        if (l16[i] > l16[b16]) b16 = i;
        if (l8[i]  > l8[b8])   b8  = i;
    }
    assert(b16 == b8);
    lfm3_ctx_free(&c16);
    lfm3_ctx_free(&c8);
    gguf_close(&g);
    unlink(path);

    printf("[PASS] test_synthetic_gguf_end_to_end (libkatsya C API + Q8_0/FP16 parity)\n");
}

static uint16_t f32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return (uint16_t)(bits >> 16);
}

/* Mathematical parity proof: on-the-fly (W_base + eff * B * A) MUST match
 * explicitly merged W_merged across attention + pre-SiLU FFN (F32, F16, BF16),
 * single-token & batched forward, scale=0 identity, hot-swap, and malformed rejection! */
static void test_lora_mathematical_parity_and_hotswap(void) {
    const char *base_path   = "/tmp/katsya_lora_base.gguf";
    const char *lora_path   = "/tmp/katsya_lora_adapter.gguf";
    const char *merged_path = "/tmp/katsya_lora_merged.gguf";
    const char *bad_path    = "/tmp/katsya_lora_bad.gguf";

    build_synthetic_qwen3_gguf(base_path);

    const uint32_t N_EMBD = 64, N_FF = 128, N_HEAD = 2, N_KV = 1, HD = 32;
    const uint32_t Q_DIM  = N_HEAD * HD;
    const uint32_t KV_DIM = N_KV * HD;
    const uint32_t RANK   = 4;
    const float    ALPHA  = 8.0f;  /* alpha / rank = 2.0 */
    const float    SCALE  = 0.5f;  /* eff = 0.5 * 2.0 = 1.0 */
    const float    EFF    = SCALE * (ALPHA / (float)RANK);

    /* Target 7 projections on layer 0 covering Q, K, V, O, FFN Gate, Up, Down
     * with mixed F32, F16, and BF16 tensor storage types! */
    typedef struct {
        const char *base_name;
        uint32_t    in_dim;
        uint32_t    out_dim;
        ggml_type_t dtype;
        float      *A; /* [RANK, in_dim] */
        float      *B; /* [out_dim, RANK] */
    } lspec_t;

    lspec_t targets[7] = {
        { "blk.0.attn_q.weight",      N_EMBD, Q_DIM,  GGML_TYPE_F32,  NULL, NULL },
        { "blk.0.attn_k.weight",      N_EMBD, KV_DIM, GGML_TYPE_F16,  NULL, NULL },
        { "blk.0.attn_v.weight",      N_EMBD, KV_DIM, GGML_TYPE_BF16, NULL, NULL },
        { "blk.0.attn_output.weight", Q_DIM,  N_EMBD, GGML_TYPE_F32,  NULL, NULL },
        { "blk.0.ffn_gate.weight",    N_EMBD, N_FF,   GGML_TYPE_F32,  NULL, NULL },
        { "blk.0.ffn_up.weight",      N_EMBD, N_FF,   GGML_TYPE_F16,  NULL, NULL },
        { "blk.0.ffn_down.weight",    N_FF,   N_EMBD, GGML_TYPE_F32,  NULL, NULL },
    };

    for (int t = 0; t < 7; t++) {
        size_t na = (size_t)RANK * targets[t].in_dim;
        size_t nb = (size_t)targets[t].out_dim * RANK;
        targets[t].A = (float *)malloc(na * sizeof(float));
        targets[t].B = (float *)malloc(nb * sizeof(float));
        assert(targets[t].A && targets[t].B);
        for (size_t i = 0; i < na; i++) {
            float v = sinf((float)(t * 17 + i) * 0.21f) * 0.12f;
            if (targets[t].dtype == GGML_TYPE_F16) v = lfm3_fp16_to_fp32(lfm3_fp32_to_fp16(v));
            else if (targets[t].dtype == GGML_TYPE_BF16) {
                uint32_t bits = (uint32_t)f32_to_bf16(v) << 16;
                memcpy(&v, &bits, 4);
            }
            targets[t].A[i] = v;
        }
        for (size_t i = 0; i < nb; i++) {
            float v = cosf((float)(t * 23 + i) * 0.19f) * 0.12f;
            if (targets[t].dtype == GGML_TYPE_F16) v = lfm3_fp16_to_fp32(lfm3_fp32_to_fp16(v));
            else if (targets[t].dtype == GGML_TYPE_BF16) {
                uint32_t bits = (uint32_t)f32_to_bf16(v) << 16;
                memcpy(&v, &bits, 4);
            }
            targets[t].B[i] = v;
        }
    }

    /* Write standard llama.cpp-compatible GGUF LoRA adapter */
    {
        buf_t b = {0};
        buf_put(&b, "GGUF", 4);
        buf_u32(&b, 3);
        buf_u64(&b, 14); /* 7 pairs = 14 tensors */
        buf_u64(&b, 4);  /* 4 metadata keys */
        buf_kv_str(&b, "general.type", "adapter");
        buf_kv_str(&b, "adapter.type", "lora");
        buf_kv_str(&b, "general.architecture", "qwen3");
        buf_kv_f32(&b, "adapter.lora.alpha", ALPHA);

        size_t offs[14], sizes[14], cur_off = 0;
        for (int t = 0; t < 7; t++) {
            size_t esz = (targets[t].dtype == GGML_TYPE_F32) ? 4 : 2;
            char na[128], nb[128];
            snprintf(na, sizeof(na), "%s.lora_a", targets[t].base_name);
            snprintf(nb, sizeof(nb), "%s.lora_b", targets[t].base_name);

            sizes[2 * t]     = (size_t)targets[t].in_dim * RANK * esz;
            offs[2 * t]      = cur_off;
            cur_off          = (cur_off + sizes[2 * t] + 31) & ~(size_t)31;

            sizes[2 * t + 1] = (size_t)RANK * targets[t].out_dim * esz;
            offs[2 * t + 1]  = cur_off;
            cur_off          = (cur_off + sizes[2 * t + 1] + 31) & ~(size_t)31;

            buf_str(&b, na); buf_u32(&b, 2); buf_u64(&b, targets[t].in_dim); buf_u64(&b, RANK);
            buf_u32(&b, (uint32_t)targets[t].dtype); buf_u64(&b, offs[2 * t]);

            buf_str(&b, nb); buf_u32(&b, 2); buf_u64(&b, RANK); buf_u64(&b, targets[t].out_dim);
            buf_u32(&b, (uint32_t)targets[t].dtype); buf_u64(&b, offs[2 * t + 1]);
        }

        buf_pad(&b, 32);
        uint8_t *payload = (uint8_t *)calloc(1, cur_off);
        assert(payload != NULL);
        for (int t = 0; t < 7; t++) {
            size_t na = (size_t)RANK * targets[t].in_dim;
            size_t nb = (size_t)targets[t].out_dim * RANK;
            if (targets[t].dtype == GGML_TYPE_F32) {
                memcpy(payload + offs[2 * t],     targets[t].A, na * 4);
                memcpy(payload + offs[2 * t + 1], targets[t].B, nb * 4);
            } else if (targets[t].dtype == GGML_TYPE_F16) {
                ggml_fp16_t *pa = (ggml_fp16_t *)(payload + offs[2 * t]);
                ggml_fp16_t *pb = (ggml_fp16_t *)(payload + offs[2 * t + 1]);
                for (size_t i = 0; i < na; i++) pa[i] = lfm3_fp32_to_fp16(targets[t].A[i]);
                for (size_t i = 0; i < nb; i++) pb[i] = lfm3_fp32_to_fp16(targets[t].B[i]);
            } else {
                uint16_t *pa = (uint16_t *)(payload + offs[2 * t]);
                uint16_t *pb = (uint16_t *)(payload + offs[2 * t + 1]);
                for (size_t i = 0; i < na; i++) pa[i] = f32_to_bf16(targets[t].A[i]);
                for (size_t i = 0; i < nb; i++) pb[i] = f32_to_bf16(targets[t].B[i]);
            }
        }
        buf_put(&b, payload, cur_off);
        free(payload);
        write_file_bytes(lora_path, b.buf, b.len);
        free(b.buf);
    }

    /* Create merged_path by copying base_path and merging W += EFF * B * A directly in FP32 */
    {
        FILE *fin = fopen(base_path, "rb");
        assert(fin != NULL);
        fseek(fin, 0, SEEK_END);
        long fsz = ftell(fin);
        fseek(fin, 0, SEEK_SET);
        uint8_t *copy = (uint8_t *)malloc((size_t)fsz);
        assert(copy && fread(copy, 1, (size_t)fsz, fin) == (size_t)fsz);
        fclose(fin);

        gguf_file_t gb;
        assert(gguf_open(&gb, base_path) == 0);
        for (int t = 0; t < 7; t++) {
            const gguf_tensor_t *wt = gguf_find_tensor(&gb, targets[t].base_name);
            assert(wt != NULL);
            size_t file_off = (size_t)((const uint8_t *)wt->data - gb.mmap_base);
            float *dst = (float *)(copy + file_off);
            for (uint32_t o = 0; o < targets[t].out_dim; o++) {
                for (uint32_t i = 0; i < targets[t].in_dim; i++) {
                    float delta = 0.0f;
                    for (uint32_t r = 0; r < RANK; r++) {
                        delta += targets[t].B[o * RANK + r] * targets[t].A[r * targets[t].in_dim + i];
                    }
                    dst[o * targets[t].in_dim + i] += EFF * delta;
                }
            }
        }
        gguf_close(&gb);
        write_file_bytes(merged_path, copy, (size_t)fsz);
        free(copy);
    }

    for (int t = 0; t < 7; t++) { free(targets[t].A); free(targets[t].B); }

    /* Compare on-the-fly LoRA vs explicitly merged model on batched prefill (5 tokens) + 1 decode step! */
    gguf_file_t g_base, g_merged;
    assert(gguf_open(&g_base, base_path) == 0);
    assert(gguf_open(&g_merged, merged_path) == 0);
    lfm3_model_t m_base, m_merged;
    assert(lfm3_model_load(&m_base, &g_base) == 0);
    assert(lfm3_model_load(&m_merged, &g_merged) == 0);

    lfm3_lora_t lora, lora_zero;
    assert(lfm3_lora_load(&lora, lora_path, &m_base, SCALE) == 0);
    assert(lora.n_tensors_matched == 7 && lora.max_rank == (int)RANK);
    assert(lfm3_lora_load(&lora_zero, lora_path, &m_base, 0.0f) == 0);

    lfm3_ctx_t c_base, c_lora, c_merged;
    assert(lfm3_ctx_init(&c_base,   &m_base,   64, 2, false) == 0);
    assert(lfm3_ctx_init(&c_lora,   &m_base,   64, 2, false) == 0);
    assert(lfm3_ctx_init(&c_merged, &m_merged, 64, 2, false) == 0);

    int32_t seq[5] = { 1, 6, 7, 8, 2 };
    float *lb = lfm3_forward_batch(&c_base, &m_base, seq, 5, true);
    float base_logits[32];
    memcpy(base_logits, lb, sizeof(base_logits));

    lfm3_ctx_set_lora(&c_lora, &m_base, &lora);
    float *ll = lfm3_forward_batch(&c_lora,   &m_base,   seq, 5, true);
    float *lm = lfm3_forward_batch(&c_merged, &m_merged, seq, 5, true);

    float max_diff_merged = 0.0f, max_diff_base = 0.0f;
    for (int i = 0; i < 32; i++) {
        float dm = fabsf(ll[i] - lm[i]);
        float db = fabsf(ll[i] - base_logits[i]);
        if (dm > max_diff_merged) max_diff_merged = dm;
        if (db > max_diff_base)   max_diff_base   = db;
    }
    /* LoRA actually shifts logits meaningfully vs base, and matches merged weights to float precision! */
    assert(max_diff_base > 1e-3f);
    assert(max_diff_merged < 1e-4f);

    /* Single-token decode step (B=1) must ALSO match merged weights exactly */
    ll = lfm3_forward_token(&c_lora,   &m_base,   9, true);
    lm = lfm3_forward_token(&c_merged, &m_merged, 9, true);
    float max_diff_tok = 0.0f;
    for (int i = 0; i < 32; i++) {
        float dm = fabsf(ll[i] - lm[i]);
        if (dm > max_diff_tok) max_diff_tok = dm;
    }
    assert(max_diff_tok < 1e-4f);

    /* Hot-swap to scale=0.0 and detach (NULL) must reproduce base logits identically */
    lfm3_ctx_set_lora(&c_lora, &m_base, &lora_zero);
    float *lz = lfm3_forward_batch(&c_lora, &m_base, seq, 5, true);
    for (int i = 0; i < 32; i++) assert(fabsf(lz[i] - base_logits[i]) < 1e-6f);

    lfm3_ctx_set_lora(&c_lora, &m_base, NULL);
    float *ld = lfm3_forward_batch(&c_lora, &m_base, seq, 5, true);
    for (int i = 0; i < 32; i++) assert(fabsf(ld[i] - base_logits[i]) < 1e-6f);

    /* Verify public libkatsya C API hot-swap */
    katsya_model_t *km = katsya_model_open(base_path);
    assert(km != NULL);
    katsya_lora_t *kl = katsya_lora_open(km, lora_path, SCALE);
    assert(kl != NULL && katsya_lora_matched_pairs(kl) == 7 && katsya_lora_max_rank(kl) == (int)RANK);
    katsya_ctx_t *kc = katsya_ctx_create(km, 64, 2, -1);
    assert(kc != NULL);
    katsya_ctx_set_lora(kc, kl);
    katsya_gen_params_t gp = katsya_default_params();
    gp.max_tokens = 4; gp.temperature = 0.0f; gp.raw_prompt = true;
    int bytes_out = 0;
    assert(katsya_generate(kc, "abc", &gp, count_tok_cb, &bytes_out) > 0);
    katsya_ctx_set_lora(kc, NULL);
    katsya_ctx_destroy(kc);
    katsya_lora_close(kl);
    katsya_model_close(km);

    /* Adversarial LoRA validation: mismatched architecture must fail cleanly */
    {
        buf_t b = {0};
        buf_put(&b, "GGUF", 4);
        buf_u32(&b, 3);
        buf_u64(&b, 0);
        buf_u64(&b, 3);
        buf_kv_str(&b, "general.type", "adapter");
        buf_kv_str(&b, "adapter.type", "lora");
        buf_kv_str(&b, "general.architecture", "lfm3"); /* mismatch vs qwen3! */
        write_file_bytes(bad_path, b.buf, b.len);
        free(b.buf);
        lfm3_lora_t bad;
        assert(lfm3_lora_load(&bad, bad_path, &m_base, 1.0f) == -1);
    }

    lfm3_ctx_free(&c_base);
    lfm3_ctx_free(&c_lora);
    lfm3_ctx_free(&c_merged);
    lfm3_lora_free(&lora);
    lfm3_lora_free(&lora_zero);
    gguf_close(&g_base);
    gguf_close(&g_merged);
    unlink(base_path); unlink(lora_path); unlink(merged_path); unlink(bad_path);

    printf("[PASS] test_lora_mathematical_parity_and_hotswap (batch_err=%.2e, decode_err=%.2e, shift=%.3f)\n",
           max_diff_merged, max_diff_tok, max_diff_base);
}

/* Build a complete 3-layer LFM3 Tri-Hybrid GGUF (L0=ShortConv, L1=SWA, L2=FullAttn) */
static void build_synthetic_lfm3_gguf(const char *path) {
    const uint32_t N_LAYER = 3;
    const uint32_t N_EMBD  = 64;
    const uint32_t N_FF    = 128;
    const uint32_t N_HEAD  = 2;
    const uint32_t N_KV    = 1;
    const uint32_t HD      = 32;
    const uint32_t VOCAB   = 32;
    const uint32_t L_CACHE = 7;

    typedef struct { const char *name; uint32_t nd; uint64_t d0, d1; size_t off; size_t nbytes; } tspec_t;
    tspec_t specs[64];
    int nt = 0;
    size_t cur_off = 0;
    #define ADD_T(nm, ndim, x0, x1) do { \
        size_t nb = (size_t)(x0) * (size_t)((ndim) > 1 ? (x1) : 1) * 4; \
        specs[nt++] = (tspec_t){ (nm), (ndim), (x0), (x1), cur_off, nb }; \
        cur_off = (cur_off + nb + 31) & ~(size_t)31; \
    } while (0)

    ADD_T("token_embd.weight",  2, N_EMBD, VOCAB);
    ADD_T("output_norm.weight", 1, N_EMBD, 1);

    char tnames[3][14][64];
    for (uint32_t il = 0; il < N_LAYER; il++) {
        snprintf(tnames[il][0], 64, "blk.%u.attn_norm.weight", il);           ADD_T(tnames[il][0], 1, N_EMBD, 1);
        snprintf(tnames[il][1], 64, "blk.%u.post_attention_norm.weight", il); ADD_T(tnames[il][1], 1, N_EMBD, 1);
        snprintf(tnames[il][2], 64, "blk.%u.ffn_norm.weight", il);            ADD_T(tnames[il][2], 1, N_EMBD, 1);
        snprintf(tnames[il][3], 64, "blk.%u.post_ffw_norm.weight", il);       ADD_T(tnames[il][3], 1, N_EMBD, 1);
        snprintf(tnames[il][4], 64, "blk.%u.ffn_gate.weight", il);            ADD_T(tnames[il][4], 2, N_EMBD, N_FF);
        snprintf(tnames[il][5], 64, "blk.%u.ffn_up.weight", il);              ADD_T(tnames[il][5], 2, N_EMBD, N_FF);
        snprintf(tnames[il][6], 64, "blk.%u.ffn_down.weight", il);            ADD_T(tnames[il][6], 2, N_FF, N_EMBD);
        if (il == 0) {
            /* ShortConv layer */
            snprintf(tnames[il][7], 64, "blk.%u.shortconv.conv.weight", il);     ADD_T(tnames[il][7], 2, L_CACHE, N_EMBD);
            snprintf(tnames[il][8], 64, "blk.%u.shortconv.in_proj.weight", il);  ADD_T(tnames[il][8], 2, N_EMBD, 3 * N_EMBD);
            snprintf(tnames[il][9], 64, "blk.%u.shortconv.out_proj.weight", il); ADD_T(tnames[il][9], 2, N_EMBD, N_EMBD);
        } else {
            /* SWA (il==1) and FullAttn (il==2) */
            snprintf(tnames[il][7],  64, "blk.%u.attn_q_norm.weight", il); ADD_T(tnames[il][7],  1, HD, 1);
            snprintf(tnames[il][8],  64, "blk.%u.attn_k_norm.weight", il); ADD_T(tnames[il][8],  1, HD, 1);
            snprintf(tnames[il][9],  64, "blk.%u.attn_q.weight", il);      ADD_T(tnames[il][9],  2, N_EMBD, N_HEAD * HD);
            snprintf(tnames[il][10], 64, "blk.%u.attn_k.weight", il);      ADD_T(tnames[il][10], 2, N_EMBD, N_KV * HD);
            snprintf(tnames[il][11], 64, "blk.%u.attn_v.weight", il);      ADD_T(tnames[il][11], 2, N_EMBD, N_KV * HD);
            snprintf(tnames[il][12], 64, "blk.%u.attn_output.weight", il); ADD_T(tnames[il][12], 2, N_HEAD * HD, N_EMBD);
            snprintf(tnames[il][13], 64, "blk.%u.attn_gate.weight", il);   ADD_T(tnames[il][13], 2, N_EMBD, N_HEAD);
        }
    }
    #undef ADD_T

    buf_t b = {0};
    buf_put(&b, "GGUF", 4);
    buf_u32(&b, 3);
    buf_u64(&b, (uint64_t)nt);
    buf_u64(&b, 13); /* n_kv */

    buf_kv_str(&b, "general.architecture", "lfm3");
    buf_kv_u32(&b, "lfm3.block_count", N_LAYER);
    buf_kv_u32(&b, "lfm3.embedding_length", N_EMBD);
    buf_kv_u32(&b, "lfm3.feed_forward_length", N_FF);
    buf_kv_u32(&b, "lfm3.attention.head_count", N_HEAD);
    buf_kv_u32(&b, "lfm3.attention.key_length", HD);
    buf_kv_u32(&b, "lfm3.attention.sliding_window", 8);
    buf_kv_u32(&b, "lfm3.shortconv.l_cache", L_CACHE);
    buf_kv_u32(&b, "lfm3.context_length", 128);
    buf_kv_f32(&b, "lfm3.attention.layer_norm_rms_epsilon", 1e-5f);
    buf_kv_f32(&b, "lfm3.rope.freq_base", 1000000.0f);

    /* head_count_kv array: [0 (ShortConv), 1 (SWA), 1 (Full)] */
    buf_str(&b, "lfm3.attention.head_count_kv");
    buf_u32(&b, GGUF_TYPE_ARRAY); buf_u32(&b, GGUF_TYPE_UINT32); buf_u64(&b, 3);
    buf_u32(&b, 0); buf_u32(&b, N_KV); buf_u32(&b, N_KV);

    /* sliding_window_pattern: [false, true, false] */
    buf_str(&b, "lfm3.attention.sliding_window_pattern");
    buf_u32(&b, GGUF_TYPE_ARRAY); buf_u32(&b, GGUF_TYPE_BOOL); buf_u64(&b, 3);
    uint8_t swa_pat[3] = { 0, 1, 0 };
    buf_put(&b, swa_pat, 3);

    for (int i = 0; i < nt; i++) {
        buf_str(&b, specs[i].name);
        buf_u32(&b, specs[i].nd);
        buf_u64(&b, specs[i].d0);
        if (specs[i].nd > 1) buf_u64(&b, specs[i].d1);
        buf_u32(&b, GGML_TYPE_F32);
        buf_u64(&b, specs[i].off);
    }

    buf_pad(&b, 32);
    uint8_t *payload = (uint8_t *)calloc(1, cur_off);
    assert(payload != NULL);
    for (int i = 0; i < nt; i++) {
        float *fp = (float *)(payload + specs[i].off);
        size_t n_el = specs[i].nbytes / 4;
        bool is_norm = (strstr(specs[i].name, "norm") != NULL);
        for (size_t k = 0; k < n_el; k++) {
            fp[k] = is_norm ? 1.0f : (sinf((float)(i * 29 + k) * 0.17f) * 0.09f);
        }
    }
    buf_put(&b, payload, cur_off);
    free(payload);
    write_file_bytes(path, b.buf, b.len);
    free(b.buf);
}

static void test_prefix_lcp_and_lfm3_checkpoints(void) {
    /* 1. Dense GQA (Qwen3) arbitrary O(1) LCP rollback exact parity */
    const char *q_path = "/tmp/katsya_lcp_qwen3.gguf";
    build_synthetic_qwen3_gguf(q_path);
    gguf_file_t gq;
    assert(gguf_open(&gq, q_path) == 0);
    lfm3_model_t mq;
    assert(lfm3_model_load(&mq, &gq) == 0);

    lfm3_ctx_t cq, cq_ref;
    assert(lfm3_ctx_init(&cq,     &mq, 64, 2, false) == 0);
    assert(lfm3_ctx_init(&cq_ref, &mq, 64, 2, false) == 0);

    int32_t seqA[7] = { 1, 6, 7, 8, 9, 10, 11 };
    int32_t seqB[6] = { 1, 6, 7, 8, 12, 13 };
    assert(lfm3_forward_batch(&cq, &mq, seqA, 7, true) != NULL);

    int cached_q = lfm3_ctx_prepare_prefix(&cq, &mq, seqB, 6);
    assert(cached_q == 4); /* Rolled back in O(1) to LCP=4! */
    float *lq     = lfm3_forward_batch(&cq,     &mq, seqB + cached_q, 6 - cached_q, true);
    float *lq_ref = lfm3_forward_batch(&cq_ref, &mq, seqB,            6,            true);
    float max_err_q = 0.0f;
    for (int i = 0; i < 32; i++) {
        float e = fabsf(lq[i] - lq_ref[i]);
        if (e > max_err_q) max_err_q = e;
    }
    assert(max_err_q < 1e-6f);
    lfm3_ctx_free(&cq); lfm3_ctx_free(&cq_ref);
    gguf_close(&gq); unlink(q_path);

    /* 2. Hybrid LFM3 (ShortConv + SWA + FullAttn) multi-checkpoint restore exact parity! */
    const char *l_path = "/tmp/katsya_ckpt_lfm3.gguf";
    build_synthetic_lfm3_gguf(l_path);
    gguf_file_t gl;
    assert(gguf_open(&gl, l_path) == 0);
    lfm3_model_t ml;
    assert(lfm3_model_load(&ml, &gl) == 0 && ml.h.arch == LFM3_ARCH_LFM3);

    lfm3_ctx_t cl, cl_ref;
    assert(lfm3_ctx_init(&cl,     &ml, 64, 2, false) == 0);
    assert(lfm3_ctx_init(&cl_ref, &ml, 64, 2, false) == 0);

    int32_t sys_pfx[5] = { 1, 6, 7, 8, 9 };
    int32_t q1_tail[6] = { 10, 11, 12, 13, 14, 15 };
    int32_t q2_full[8] = { 1, 6, 7, 8, 9, 20, 21, 22 };

    /* Prefill system+tools, save Slot 0 checkpoint, then run question 1 & save Slot 1 */
    lfm3_forward_batch(&cl, &ml, sys_pfx, 5, false);
    assert(lfm3_ctx_save_checkpoint(&cl, &ml, 0) == 0);
    assert(lfm3_forward_batch(&cl, &ml, q1_tail, 6, true) != NULL);
    assert(lfm3_ctx_save_checkpoint(&cl, &ml, 1) == 0);
    assert(cl.ckpts[0].valid && cl.ckpts[1].valid);

    /* Question 2 diverges after sys_pfx -> must restore Slot 0 (cached=5) & invalidate Slot 1! */
    int cached_l = lfm3_ctx_prepare_prefix(&cl, &ml, q2_full, 8);
    assert(cached_l == 5);
    assert(cl.ckpts[0].valid && !cl.ckpts[1].valid);
    float *ll     = lfm3_forward_batch(&cl,     &ml, q2_full + cached_l, 8 - cached_l, true);
    float *ll_ref = lfm3_forward_batch(&cl_ref, &ml, q2_full,            8,            true);
    float max_err_l = 0.0f;
    for (int i = 0; i < 32; i++) {
        float e = fabsf(ll[i] - ll_ref[i]);
        if (e > max_err_l) max_err_l = e;
    }
    assert(max_err_l < 1e-6f);
    lfm3_ctx_free(&cl); lfm3_ctx_free(&cl_ref);
    gguf_close(&gl); unlink(l_path);

    /* 3. Parallel lfm3_lora_apply_pool vs single-thread exact parity (4 threads, B=8, out=512) */
    const int IN = 512, OUT = 512, R = 8, B = 8;
    float *A = (float *)malloc((size_t)R * IN * sizeof(float));
    float *Bm = (float *)malloc((size_t)OUT * R * sizeof(float));
    float *act = (float *)malloc((size_t)B * IN * sizeof(float));
    float *o1  = (float *)calloc((size_t)B * OUT, sizeof(float));
    float *o4  = (float *)calloc((size_t)B * OUT, sizeof(float));
    assert(A && Bm && act && o1 && o4);
    for (int i = 0; i < R * IN; i++)   A[i]   = sinf((float)i * 0.07f) * 0.1f;
    for (int i = 0; i < OUT * R; i++)  Bm[i]  = cosf((float)i * 0.09f) * 0.1f;
    for (int i = 0; i < B * IN; i++)   act[i] = sinf((float)i * 0.11f) * 0.5f;

    lfm3_lora_pair_t lp = {
        .a_data = A, .b_data = Bm, .a_type = GGML_TYPE_F32, .b_type = GGML_TYPE_F32,
        .in_dim = IN, .out_dim = OUT, .rank = R,
        .a_row_bytes = (size_t)IN * 4, .b_row_bytes = (size_t)R * 4, .alpha_scale = 2.0f
    };
    lfm3_pool_t *pool = lfm3_pool_create(4);
    assert(pool != NULL);
    lfm3_lora_apply(&lp, act, o1, B, 0.5f);
    lfm3_lora_apply_pool(pool, &lp, act, o4, B, 0.5f);
    float max_err_p = 0.0f;
    for (int i = 0; i < B * OUT; i++) {
        float e = fabsf(o1[i] - o4[i]);
        if (e > max_err_p) max_err_p = e;
    }
    assert(max_err_p < 1e-6f);
    lfm3_pool_destroy(pool);
    free(o4); free(o1); free(act); free(Bm); free(A);

    printf("[PASS] test_prefix_lcp_and_lfm3_checkpoints (qwen3_err=%.2e, lfm3_ckpt_err=%.2e, lora_pool_err=%.2e)\n",
           max_err_q, max_err_l, max_err_p);
}

static void test_tool_parser_and_sandbox(void) {
    lfm3_tool_call_t calls[4];

    const char *t1 = "Let me check.\n<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"Makefile\", \"start_line\": 1}}</tool_call>";
    int n1 = lfm3_parse_tool_calls(t1, calls, 4);
    assert(n1 == 1 && strcmp(calls[0].name, "read_file") == 0);
    char p[64] = {0};
    assert(lfm3_json_get_string(calls[0].arguments_json, "path", p, sizeof(p)) && strcmp(p, "Makefile") == 0);
    lfm3_tool_calls_free(calls, n1);

    const char *t2 = "<think>Maybe <tool_call>{\"name\":\"bash\"}</tool_call></think>\n"
                     "<tool_call>\n<function=read_file>\n<parameter=path>\nMakefile\n</parameter>\n"
                     "<parameter=start_line>\n10\n</parameter>\n</function>\n</tool_call>";
    int n2 = lfm3_parse_tool_calls(t2, calls, 4);
    assert(n2 == 1 && strcmp(calls[0].name, "read_file") == 0);
    int sl = 0;
    assert(lfm3_json_get_int(calls[0].arguments_json, "start_line", &sl) && sl == 10);
    lfm3_tool_calls_free(calls, n2);

    const char *j1 = "{\"outer\": \"C:\\\\\", \"nested\": {\"stream\": true}, \"stream\": false, \"u\": \"\\u0041\\u003c\"}";
    char sbuf[64] = {0};
    bool bval = true;
    assert(lfm3_json_get_string(j1, "outer", sbuf, sizeof(sbuf)) && strcmp(sbuf, "C:\\") == 0);
    assert(lfm3_json_get_bool(j1, "stream", &bval) && bval == false);
    assert(lfm3_json_get_string(j1, "u", sbuf, sizeof(sbuf)) && strcmp(sbuf, "A<") == 0);

    lfm3_agent_cfg_t acfg = { .work_dir = "/tmp", .safe_mode = false, .bash_timeout_s = 5 };
    char *bres = lfm3_execute_tool(&acfg, "bash", "{\"command\": \"echo hi && exit 7\"}");
    int ec = 0;
    assert(lfm3_json_get_int(bres, "exit_code", &ec) && ec == 7);
    free(bres);

    const char *t3 = "<tool_call>\n```json\n{\"name\": \"log_triage\", \"arguments\": {\"file_path\": \"app.log\"}}\n```\n";
    int n3 = lfm3_parse_tool_calls(t3, calls, 4);
    assert(n3 == 1 && strcmp(calls[0].name, "log_triage") == 0);
    lfm3_tool_calls_free(calls, n3);

    const char *t4 = "Sure! {\"name\": \"sys_diag\", \"arguments\": {}}";
    int n4 = lfm3_parse_tool_calls(t4, calls, 4);
    assert(n4 == 1 && strcmp(calls[0].name, "sys_diag") == 0);
    lfm3_tool_calls_free(calls, n4);

    char *jv = lfm3_extract_valid_json("Here is JSON:\n```json\n{\"service\": \"auth\", \"severity\": \"high\"}\n```");
    assert(jv && strstr(jv, "\"service\"") != NULL);
    free(jv);
    assert(lfm3_extract_valid_json("Not valid {json: broken}") == NULL);

    /* Relative fixtures dir (portable on any clone!) */
    const char *fdir = getenv("KATSYA_FIXTURES_DIR");
    if (!fdir || !fdir[0]) fdir = "tests/fixtures";
    lfm3_agent_cfg_t ro = { .work_dir = fdir, .readonly_mode = true };
    char *ro_b = lfm3_execute_tool(&ro, "bash", "{\"cmd\": \"echo nope\"}");
    assert(strstr(ro_b, "disabled") != NULL);
    free(ro_b);
    char *sd = lfm3_execute_tool(&ro, "sys_diag", "{}");
    assert(strstr(sd, "mem_total_mb") != NULL);
    free(sd);
    char *trav = lfm3_execute_tool(&ro, "read_file", "{\"path\": \"/etc/passwd\"}");
    assert(strstr(trav, "error") != NULL);
    free(trav);
    char *lt = lfm3_execute_tool(&ro, "log_triage", "{\"path\": \"prod_incident.log\"}");
    assert(strstr(lt, "203.0.113.77") != NULL && strstr(lt, "\"http_5xx\":8") != NULL);
    free(lt);
    char *sa = lfm3_execute_tool(&ro, "sec_audit", "{\"path\": \"vuln_app.py\"}");
    assert(strstr(sa, "CWE-89") != NULL && strstr(sa, "CWE-798") != NULL);
    free(sa);
    assert(lfm3_parse_tool_calls("<think><tool_call>{\"name\":\"bash\",\"arguments\":{}}</tool_call>", calls, 4) == 0);

    printf("[PASS] test_tool_parser_and_sandbox (zero hardcoded paths)\n");
}

int main(void) {
    lfm3_quant_init();
    test_fp16_lut();
    test_q8_kv_kernels();
    test_quant_kernels_synthetic();
    test_gguf_adversarial_malformed();
    test_pool_concurrency_stress();
    test_synthetic_gguf_end_to_end();
    test_lora_mathematical_parity_and_hotswap();
    test_prefix_lcp_and_lfm3_checkpoints();
    test_tool_parser_and_sandbox();
    printf("\nALL HERMETIC UNIT TESTS PASSED!\n");
    return 0;
}
