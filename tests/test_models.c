#include "lfm3_gguf.h"
#include "lfm3_quant.h"
#include "lfm3_tokenizer.h"
#include "lfm3_model.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Optional real-model parity suite: set KATSYA_MODEL_DIR=/path/to/models to run.
 * Never fails on machines without local GGUF downloads (skips missing models cleanly). */

static void build_path(char *out, size_t cap, const char *dir, const char *rel) {
    snprintf(out, cap, "%s/%s", dir, rel);
}

static void test_lfm3_real(const char *dir) {
    char p_q4km[512], p_q40[512];
    build_path(p_q4km, sizeof(p_q4km), dir, "lfm3-1.7b-pi-tek/LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf");
    build_path(p_q40,  sizeof(p_q40),  dir, "lfm3-vl-2b/LFM3-VL-2B-QAD-Q4_0.gguf");

    gguf_file_t g;
    if (gguf_open(&g, p_q4km) == 0) {
        lfm3_model_t m;
        assert(lfm3_model_load(&m, &g) == 0);
        assert(m.h.arch == LFM3_ARCH_LFM3);

        /* Verify Q4_K + Q6_K on real weights */
        const int K = m.h.n_embd;
        float *act  = (float *)malloc((size_t)K * sizeof(float));
        float *row0 = (float *)malloc((size_t)K * sizeof(float));
        block_q8_K *aq8k = (block_q8_K *)malloc((size_t)(K / QK_K) * sizeof(block_q8_K));
        for (int i = 0; i < K; i++) act[i] = sinf((float)i * 0.037f) * 0.75f;
        lfm3_quantize_row_q8_K(act, aq8k, K);

        lfm3_dequantize_row(GGML_TYPE_Q4_K, m.layers[0].ffn_gate.data, row0, K);
        float ref4 = lfm3_vec_dot_f32(K, row0, act);
        float got4 = lfm3_vec_dot_q4_K_q8_K(K, m.layers[0].ffn_gate.data, aq8k);
        assert(fabsf(got4 - ref4) < 0.05f);

        const uint8_t *q6 = (const uint8_t *)m.tok_embd.data + 597 * m.tok_embd.row_bytes;
        lfm3_dequantize_row(GGML_TYPE_Q6_K, q6, row0, K);
        float ref6 = lfm3_vec_dot_f32(K, row0, act);
        float got6 = lfm3_vec_dot_q6_K_q8_K(K, q6, aq8k);
        assert(fabsf(got6 - ref6) < 0.05f);

        /* Exact llama-tokenize parity incl. \p{N}{1,3} */
        lfm3_tokenizer_t tok;
        assert(lfm3_tokenizer_init(&tok, &g) == 0);
        int32_t ids[64];
        const char *s3 = "{\"ip\":\"203.0.113.77\",\"line\":14,\"cwe\":\"CWE-798\"}";
        int32_t exp3[] = {38184, 564, 41565, 12350, 22, 24, 22, 11216, 22, 3055, 24974, 1421, 6380, 1035, 2011, 75, 711, 41565, 43, 23934, 21, 26646, 106654};
        int n3 = lfm3_tokenize(&tok, s3, strlen(s3), ids, 64, true);
        assert(n3 == 23);
        for (int i = 0; i < 23; i++) assert(ids[i] == exp3[i]);
        lfm3_tokenizer_free(&tok);

        free(aq8k); free(row0); free(act);
        gguf_close(&g);
        printf("[PASS] real LFM3-1.7B Q4_K/Q6_K + tokenizer parity\n");
    } else {
        printf("[SKIP] LFM3-1.7B not found at %s\n", p_q4km);
    }

    if (gguf_open(&g, p_q40) == 0) {
        lfm3_model_t m;
        assert(lfm3_model_load(&m, &g) == 0);
        int K0 = m.h.n_embd;
        float *a0 = (float *)calloc((size_t)K0, sizeof(float));
        float *d0 = (float *)calloc((size_t)K0, sizeof(float));
        block_q8_0_fast *aq80 = (block_q8_0_fast *)malloc((size_t)(K0 / QK8_0) * sizeof(block_q8_0_fast));
        for (int i = 0; i < K0; i++) a0[i] = cosf((float)i * 0.051f) * 0.5f;
        lfm3_quantize_row_q8_0(a0, aq80, K0);
        lfm3_dequantize_row(GGML_TYPE_Q4_0, m.layers[0].ffn_gate.data, d0, K0);
        float rf0 = lfm3_vec_dot_f32(K0, d0, a0);
        float gt0 = lfm3_vec_dot_q4_0_q8_0(K0, m.layers[0].ffn_gate.data, aq80);
        assert(fabsf(gt0 - rf0) < 0.05f);
        free(aq80); free(d0); free(a0);
        gguf_close(&g);
        printf("[PASS] real LFM3-VL-2B Q4_0 parity\n");
    } else {
        printf("[SKIP] LFM3-VL-2B not found at %s\n", p_q40);
    }
}

static void test_dense_real(const char *dir) {
    char p_qwen3[512], p_llama[512], p_qwen2[512], p_smol[512];
    build_path(p_qwen3, sizeof(p_qwen3), dir, "bench-tmp/Qwen3-1.7B-Q4_K_M.gguf");
    build_path(p_llama, sizeof(p_llama), dir, "llama-3.2-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf");
    build_path(p_qwen2, sizeof(p_qwen2), dir, "qwen2.5-1.5b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf");
    build_path(p_smol,  sizeof(p_smol),  dir, "smollm2-1.7b/SmolLM2-1.7B-Instruct-Q4_K_M.gguf");

    gguf_file_t g;
    if (gguf_open(&g, p_qwen3) == 0) {
        lfm3_model_t m;
        assert(lfm3_model_load(&m, &g) == 0 && m.h.arch == LFM3_ARCH_QWEN3);
        lfm3_tokenizer_t tok;
        assert(lfm3_tokenizer_init(&tok, &g) == 0);
        const char *p = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        int32_t ids[64];
        int n = lfm3_tokenize(&tok, p, strlen(p), ids, 64, true);
        assert(n == 19);
        lfm3_ctx_t c16, c8;
        assert(lfm3_ctx_init(&c16, &m, 128, 2, false) == 0);
        assert(lfm3_ctx_init(&c8,  &m, 128, 2, true)  == 0);
        float *l16 = lfm3_forward_batch(&c16, &m, ids, n, true);
        float *l8  = lfm3_forward_batch(&c8,  &m, ids, n, true);
        int b16 = 0, b8 = 0;
        for (int i = 1; i < m.h.n_vocab; i++) {
            if (l16[i] > l16[b16]) b16 = i;
            if (l8[i]  > l8[b8])   b8  = i;
        }
        assert(b16 == b8);
        lfm3_ctx_free(&c16); lfm3_ctx_free(&c8);
        lfm3_tokenizer_free(&tok); gguf_close(&g);
        printf("[PASS] real Qwen3-1.7B FP16 vs Q8_0 KV exact top-1 parity\n");
    } else {
        printf("[SKIP] Qwen3-1.7B not found\n");
    }

    if (gguf_open(&g, p_llama) == 0) {
        lfm3_model_t m;
        assert(lfm3_model_load(&m, &g) == 0 && m.h.arch == LFM3_ARCH_LLAMA);
        lfm3_tokenizer_t tok;
        assert(lfm3_tokenizer_init(&tok, &g) == 0 && tok.eot_id == 128009);
        lfm3_tokenizer_free(&tok); gguf_close(&g);
        printf("[PASS] real Llama-3.2-1B load + tokenizer\n");
    } else {
        printf("[SKIP] Llama-3.2-1B not found\n");
    }

    if (gguf_open(&g, p_qwen2) == 0) {
        lfm3_model_t m;
        assert(lfm3_model_load(&m, &g) == 0 && m.h.arch == LFM3_ARCH_QWEN2);
        assert(m.layers[0].bq && m.layers[0].bk && m.layers[0].bv);
        gguf_close(&g);
        printf("[PASS] real Qwen2.5-1.5B load + QKV biases\n");
    } else {
        printf("[SKIP] Qwen2.5-1.5B not found\n");
    }

    if (gguf_open(&g, p_smol) == 0) {
        lfm3_model_t m;
        assert(lfm3_model_load(&m, &g) == 0 && m.h.arch == LFM3_ARCH_LLAMA);
        lfm3_tokenizer_t tok;
        assert(lfm3_tokenizer_init(&tok, &g) == 0 && tok.max_digit_chunk == 1);
        lfm3_tokenizer_free(&tok); gguf_close(&g);
        printf("[PASS] real SmolLM2-1.7B load + smollm \\p{N}\n");
    } else {
        printf("[SKIP] SmolLM2-1.7B not found\n");
    }
}

int main(void) {
    lfm3_quant_init();
    const char *dir = getenv("KATSYA_MODEL_DIR");
    if (!dir || !dir[0]) {
        printf("[INFO] KATSYA_MODEL_DIR not set; skipping local real-model parity tests.\n");
        printf("       Example: KATSYA_MODEL_DIR=/path/to/models make test-models\n");
        return 0;
    }
    test_lfm3_real(dir);
    test_dense_real(dir);
    printf("\nALL REAL-MODEL PARITY TESTS COMPLETED!\n");
    return 0;
}
