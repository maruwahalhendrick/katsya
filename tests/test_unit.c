#include "lfm3_gguf.h"
#include "lfm3_quant.h"
#include "lfm3_tokenizer.h"
#include "lfm3_model.h"
#include "lfm3_agent.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MODEL_Q4KM  "/home/marwhal/models/lfm3-1.7b-pi-tek/LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf"
#define MODEL_Q40   "/home/marwhal/models/lfm3-vl-2b/LFM3-VL-2B-QAD-Q4_0.gguf"
#define MODEL_QWEN3 "/home/marwhal/models/bench-tmp/Qwen3-1.7B-Q4_K_M.gguf"
#define MODEL_LLAMA "/home/marwhal/models/llama-3.2-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
#define MODEL_QWEN2 "/home/marwhal/models/qwen2.5-1.5b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
#define MODEL_SMOL  "/home/marwhal/models/smollm2-1.7b/SmolLM2-1.7B-Instruct-Q4_K_M.gguf"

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

static void test_quant_kernels_against_real_gguf(void) {
    gguf_file_t g;
    assert(gguf_open(&g, MODEL_Q4KM) == 0);
    lfm3_model_t m;
    assert(lfm3_model_load(&m, &g) == 0);

    const int K = m.h.n_embd; /* 2048 */
    float *act = (float *)malloc((size_t)K * sizeof(float));
    float *row0 = (float *)malloc((size_t)K * sizeof(float));
    float *row1 = (float *)malloc((size_t)K * sizeof(float));
    block_q8_K *aq8k = (block_q8_K *)malloc((size_t)(K / QK_K) * sizeof(block_q8_K));
    for (int i = 0; i < K; i++) act[i] = sinf((float)i * 0.037f) * 0.75f;
    lfm3_quantize_row_q8_K(act, aq8k, K);

    /* Test Q4_K kernel on blk.0.ffn_gate */
    const lfm3_weight_t *w4k = &m.layers[0].ffn_gate;
    assert(w4k->type == GGML_TYPE_Q4_K);
    const uint8_t *p0 = (const uint8_t *)w4k->data;
    const uint8_t *p1 = p0 + w4k->row_bytes;
    lfm3_dequantize_row(GGML_TYPE_Q4_K, p0, row0, K);
    lfm3_dequantize_row(GGML_TYPE_Q4_K, p1, row1, K);
    float ref0 = lfm3_vec_dot_f32(K, row0, act);
    float ref1 = lfm3_vec_dot_f32(K, row1, act);
    float got0 = lfm3_vec_dot_q4_K_q8_K(K, p0, aq8k);
    float got2_0 = 0.0f, got2_1 = 0.0f;
    lfm3_vec_dot_q4_K_q8_K_2row(K, p0, p1, aq8k, &got2_0, &got2_1);
    float b_out[2] = {0};
    block_q8_K *acts2 = (block_q8_K *)malloc(2 * (size_t)(K / QK_K) * sizeof(block_q8_K));
    memcpy(acts2, aq8k, (size_t)(K / QK_K) * sizeof(block_q8_K));
    memcpy(acts2 + (K / QK_K), aq8k, (size_t)(K / QK_K) * sizeof(block_q8_K));
    lfm3_vec_dot_q4_K_q8_K_batch(K, p0, acts2, K / QK_K, 2, b_out);

    assert(fabsf(got0 - ref0) < 0.05f);
    assert(fabsf(got2_0 - got0) < 1e-5f);
    assert(fabsf(got2_1 - ref1) < 0.05f);
    assert(fabsf(b_out[0] - got0) < 1e-5f && fabsf(b_out[1] - got0) < 1e-5f);
    printf("[PASS] test_q4_K (ref0=%.4f got0=%.4f, ref1=%.4f got1=%.4f)\n", ref0, got0, ref1, got2_1);

    /* Test Q6_K kernel on token_embd */
    const lfm3_weight_t *w6k = &m.tok_embd;
    assert(w6k->type == GGML_TYPE_Q6_K);
    const uint8_t *q6_0 = (const uint8_t *)w6k->data + 597 * w6k->row_bytes;
    const uint8_t *q6_1 = q6_0 + w6k->row_bytes;
    lfm3_dequantize_row(GGML_TYPE_Q6_K, q6_0, row0, K);
    lfm3_dequantize_row(GGML_TYPE_Q6_K, q6_1, row1, K);
    float r6_0 = lfm3_vec_dot_f32(K, row0, act);
    float r6_1 = lfm3_vec_dot_f32(K, row1, act);
    float g6_0 = lfm3_vec_dot_q6_K_q8_K(K, q6_0, aq8k);
    float g6_20 = 0.0f, g6_21 = 0.0f;
    lfm3_vec_dot_q6_K_q8_K_2row(K, q6_0, q6_1, aq8k, &g6_20, &g6_21);
    lfm3_vec_dot_q6_K_q8_K_batch(K, q6_0, acts2, K / QK_K, 2, b_out);

    assert(fabsf(g6_0 - r6_0) < 0.05f);
    assert(fabsf(g6_20 - g6_0) < 1e-5f);
    assert(fabsf(g6_21 - r6_1) < 0.05f);
    assert(fabsf(b_out[0] - g6_0) < 1e-5f && fabsf(b_out[1] - g6_0) < 1e-5f);
    printf("[PASS] test_q6_K (ref0=%.4f got0=%.4f, ref1=%.4f got1=%.4f)\n", r6_0, g6_0, r6_1, g6_21);

    free(acts2); free(aq8k); free(row0); free(row1); free(act);
    gguf_close(&g);

    /* Test Q4_0 kernel on LFM3-VL-2B-QAD-Q4_0 */
    if (gguf_open(&g, MODEL_Q40) == 0 && lfm3_model_load(&m, &g) == 0) {
        const lfm3_weight_t *w40 = &m.layers[0].ffn_gate;
        assert(w40->type == GGML_TYPE_Q4_0);
        int K0 = m.h.n_embd;
        float *a0 = (float *)calloc((size_t)K0, sizeof(float));
        float *d0 = (float *)calloc((size_t)K0, sizeof(float));
        float *d1 = (float *)calloc((size_t)K0, sizeof(float));
        block_q8_0_fast *aq80 = (block_q8_0_fast *)malloc((size_t)(K0 / QK8_0) * sizeof(block_q8_0_fast));
        for (int i = 0; i < K0; i++) a0[i] = cosf((float)i * 0.051f) * 0.5f;
        lfm3_quantize_row_q8_0(a0, aq80, K0);

        const uint8_t *r0p = (const uint8_t *)w40->data;
        const uint8_t *r1p = r0p + w40->row_bytes;
        lfm3_dequantize_row(GGML_TYPE_Q4_0, r0p, d0, K0);
        lfm3_dequantize_row(GGML_TYPE_Q4_0, r1p, d1, K0);
        float rf0 = lfm3_vec_dot_f32(K0, d0, a0);
        float rf1 = lfm3_vec_dot_f32(K0, d1, a0);
        float gt0 = lfm3_vec_dot_q4_0_q8_0(K0, r0p, aq80);
        float gt20 = 0.0f, gt21 = 0.0f;
        lfm3_vec_dot_q4_0_q8_0_2row(K0, r0p, r1p, aq80, &gt20, &gt21);
        assert(fabsf(gt0 - rf0) < 0.05f);
        assert(fabsf(gt20 - gt0) < 1e-4f);
        assert(fabsf(gt21 - rf1) < 0.05f);
        printf("[PASS] test_q4_0 (ref0=%.4f got0=%.4f, ref1=%.4f got1=%.4f)\n", rf0, gt0, rf1, gt21);
        free(aq80); free(d1); free(d0); free(a0);
        gguf_close(&g);
    }
}

static void test_tokenizer_parity(void) {
    gguf_file_t g;
    assert(gguf_open(&g, MODEL_Q4KM) == 0);
    lfm3_tokenizer_t tok;
    assert(lfm3_tokenizer_init(&tok, &g) == 0);

    /* Gold reference 1 from llama-tokenize: "The capital of France is" -> [597, 5205, 302, 3980, 355] */
    int32_t ids[64];
    int n = lfm3_tokenize(&tok, "The capital of France is", 24, ids, 64, true);
    int32_t exp1[] = {597, 5205, 302, 3980, 355};
    printf("tok1 (%d):", n);
    for (int i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\n");
    assert(n == 5);
    for (int i = 0; i < 5; i++) assert(ids[i] == exp1[i]);

    /* Gold reference 2 from llama-tokenize */
    const char *s2 = "<|startoftext|><|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think></think>";
    int32_t exp2[] = {124894, 124899, 5922, 207, 2992, 355, 229, 26, 19, 26, 39, 124900, 207, 124899, 63514, 207, 124901, 124902};
    int n2 = lfm3_tokenize(&tok, s2, strlen(s2), ids, 64, true);
    printf("tok2 (%d):", n2);
    for (int i = 0; i < n2; i++) printf(" %d", ids[i]);
    printf("\n");
    assert(n2 == 18);
    for (int i = 0; i < 18; i++) assert(ids[i] == exp2[i]);

    char *rt = lfm3_detokenize(&tok, ids, n2, false);
    assert(strcmp(rt, s2) == 0);
    free(rt);

    /* Gold reference 3: multi-digit grouping \p{N}{1,3} for lfm2 (IPs, line numbers, CWE IDs!) */
    const char *s3 = "{\"ip\":\"203.0.113.77\",\"line\":14,\"cwe\":\"CWE-798\"}";
    int32_t exp3[] = {38184, 564, 41565, 12350, 22, 24, 22, 11216, 22, 3055, 24974, 1421, 6380, 1035, 2011, 75, 711, 41565, 43, 23934, 21, 26646, 106654};
    int n3 = lfm3_tokenize(&tok, s3, strlen(s3), ids, 64, true);
    assert(n3 == 23);
    for (int i = 0; i < 23; i++) assert(ids[i] == exp3[i]);

    lfm3_tokenizer_free(&tok);
    gguf_close(&g);
    printf("[PASS] test_tokenizer_parity (100%% exact match with llama-tokenize incl. multi-digit \\p{N}{1,3}!)\n");
}

static void test_tool_parser(void) {
    lfm3_tool_call_t calls[4];

    const char *t1 = "Let me check.\n<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"Makefile\", \"start_line\": 1}}</tool_call>";
    int n1 = lfm3_parse_tool_calls(t1, calls, 4);
    assert(n1 == 1);
    assert(strcmp(calls[0].name, "read_file") == 0);
    char p[64] = {0};
    assert(lfm3_json_get_string(calls[0].arguments_json, "path", p, sizeof(p)));
    assert(strcmp(p, "Makefile") == 0);
    lfm3_tool_calls_free(calls, n1);

    /* Format B with typed int/bool & string parameters */
    const char *t2 = "<think>Maybe <tool_call>{\"name\":\"bash\"}</tool_call></think>\n"
                     "<tool_call>\n<function=read_file>\n<parameter=path>\nMakefile\n</parameter>\n"
                     "<parameter=start_line>\n10\n</parameter>\n</function>\n</tool_call>";
    int n2 = lfm3_parse_tool_calls(t2, calls, 4);
    assert(n2 == 1);
    assert(strcmp(calls[0].name, "read_file") == 0);
    int sl = 0;
    assert(lfm3_json_get_int(calls[0].arguments_json, "start_line", &sl) && sl == 10);
    lfm3_tool_calls_free(calls, n2);

    /* JSON edge cases: escaped trailing backslash \\" + nested depth isolation + \uXXXX */
    const char *j1 = "{\"outer\": \"C:\\\\\", \"nested\": {\"stream\": true}, \"stream\": false, \"u\": \"\\u0041\\u003c\"}";
    char sbuf[64] = {0};
    bool bval = true;
    assert(lfm3_json_get_string(j1, "outer", sbuf, sizeof(sbuf)) && strcmp(sbuf, "C:\\") == 0);
    assert(lfm3_json_get_bool(j1, "stream", &bval) && bval == false);
    assert(lfm3_json_get_string(j1, "u", sbuf, sizeof(sbuf)) && strcmp(sbuf, "A<") == 0);

    /* Tool execution: bash non-zero exit code must NOT be masked as 0 */
    lfm3_agent_cfg_t acfg = { .work_dir = "/tmp", .safe_mode = false, .bash_timeout_s = 5 };
    char *bres = lfm3_execute_tool(&acfg, "bash", "{\"command\": \"echo hi && exit 7\"}");
    int ec = 0;
    assert(lfm3_json_get_int(bres, "exit_code", &ec) && ec == 7);
    free(bres);

    /* Self-healing parser: markdown-fenced tool call + bare JSON fallback + JSON extractor */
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

    /* Read-only mode blocks bash/write/edit; sys_diag works; path traversal blocked; unclosed <think> rejected */
    lfm3_agent_cfg_t ro = { .work_dir = "/home/marwhal/katsya/tests/fixtures", .readonly_mode = true };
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

    printf("[PASS] test_tool_parser + self-healing + JSON validator + pre-digest tools + sandbox\n");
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

static void test_qwen3_arch_and_parity(void) {
    gguf_file_t g;
    if (gguf_open(&g, MODEL_QWEN3) != 0) {
        printf("[SKIP] test_qwen3_arch_and_parity (model not found)\n");
        return;
    }
    lfm3_model_t m;
    assert(lfm3_model_load(&m, &g) == 0);
    assert(m.h.arch == LFM3_ARCH_QWEN3);
    assert(m.h.n_layer == 28 && m.h.n_embd == 2048 && m.h.n_head == 16 && m.h.n_head_kv_default == 8);

    lfm3_tokenizer_t tok;
    assert(lfm3_tokenizer_init(&tok, &g) == 0);

    const char *p = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    int32_t ids[64];
    int n = lfm3_tokenize(&tok, p, strlen(p), ids, 64, true);
    int32_t exp[] = {151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271};
    assert(n == 19);
    for (int i = 0; i < n; i++) assert(ids[i] == exp[i]);

    /* Verify FP16 KV vs Q8_0 KV produce identical top-1 greedy token on Qwen3! */
    lfm3_ctx_t ctx_f16, ctx_q8;
    assert(lfm3_ctx_init(&ctx_f16, &m, 128, 2, false) == 0);
    assert(lfm3_ctx_init(&ctx_q8,  &m, 128, 2, true)  == 0);
    assert(ctx_q8.state_bytes < ctx_f16.state_bytes);

    float *lf16 = lfm3_forward_batch(&ctx_f16, &m, ids, n, true);
    float *lq8  = lfm3_forward_batch(&ctx_q8,  &m, ids, n, true);
    int best_f16 = 0, best_q8 = 0;
    for (int i = 1; i < m.h.n_vocab; i++) {
        if (lf16[i] > lf16[best_f16]) best_f16 = i;
        if (lq8[i]  > lq8[best_q8])   best_q8  = i;
    }
    assert(best_f16 == best_q8);
    size_t plen = 0;
    const char *piece = lfm3_token_to_bytes(&tok, best_q8, &plen);
    printf("[PASS] test_qwen3_arch_and_parity (top1=%d '%.*s', f16_state=%.1fMB vs q8_state=%.1fMB)\n",
           best_q8, (int)plen, piece,
           (double)ctx_f16.state_bytes / (1024.0 * 1024.0),
           (double)ctx_q8.state_bytes  / (1024.0 * 1024.0));

    lfm3_ctx_free(&ctx_f16);
    lfm3_ctx_free(&ctx_q8);
    lfm3_tokenizer_free(&tok);
    gguf_close(&g);
}

static void test_llama32_and_qwen25_parity(void) {
    gguf_file_t g;
    if (gguf_open(&g, MODEL_LLAMA) == 0) {
        lfm3_model_t m;
        assert(lfm3_model_load(&m, &g) == 0);
        assert(m.h.arch == LFM3_ARCH_LLAMA && !m.h.rope_neox);
        assert(m.h.n_layer == 16 && m.h.n_embd == 2048 && m.h.n_head == 32 && m.h.n_head_kv_default == 8);
        lfm3_tokenizer_t tok;
        assert(lfm3_tokenizer_init(&tok, &g) == 0);
        assert(tok.eot_id == 128009);
        const char *p = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nIP=203.0.113.77 CWE-798<|eot_id|>";
        int32_t ids[64];
        int n = lfm3_tokenize(&tok, p, strlen(p), ids, 64, true);
        int32_t exp[] = {128000, 128006, 882, 128007, 271, 3378, 28, 9639, 13, 15, 13, 8190, 13, 2813, 51960, 12, 26519, 128009};
        assert(n == 18);
        for (int i = 0; i < n; i++) assert(ids[i] == exp[i]);
        lfm3_tokenizer_free(&tok);
        gguf_close(&g);
        printf("[PASS] test_llama32_load_and_tokenizer_parity (18/18 exact match with llama-tokenize!)\n");
    } else {
        printf("[SKIP] test_llama32_load_and_tokenizer_parity (model not found)\n");
    }

    if (gguf_open(&g, MODEL_QWEN2) == 0) {
        lfm3_model_t m;
        assert(lfm3_model_load(&m, &g) == 0);
        assert(m.h.arch == LFM3_ARCH_QWEN2 && m.h.rope_neox);
        assert(m.h.n_layer == 28 && m.h.n_embd == 1536 && m.h.n_head == 12 && m.h.n_head_kv_default == 2);
        assert(m.layers[0].bq != NULL && m.layers[0].bk != NULL && m.layers[0].bv != NULL);
        lfm3_tokenizer_t tok;
        assert(lfm3_tokenizer_init(&tok, &g) == 0);
        const char *p = "<|im_start|>user\nIP=203.0.113.77 CWE-798<|im_end|>";
        int32_t ids[64];
        int n = lfm3_tokenize(&tok, p, strlen(p), ids, 64, true);
        int32_t exp[] = {151644, 872, 198, 3298, 28, 17, 15, 18, 13, 15, 13, 16, 16, 18, 13, 22, 22, 50860, 12, 22, 24, 23, 151645};
        assert(n == 23);
        for (int i = 0; i < n; i++) assert(ids[i] == exp[i]);
        lfm3_tokenizer_free(&tok);
        gguf_close(&g);
        printf("[PASS] test_qwen25_load_and_tokenizer_parity (23/23 exact match + QKV biases verified!)\n");
    } else {
        printf("[SKIP] test_qwen25_load_and_tokenizer_parity (model not found)\n");
    }

    if (gguf_open(&g, MODEL_SMOL) == 0) {
        lfm3_model_t m;
        assert(lfm3_model_load(&m, &g) == 0);
        assert(m.h.arch == LFM3_ARCH_LLAMA && !m.h.rope_neox);
        assert(m.h.n_layer == 24 && m.h.n_embd == 2048 && m.h.n_head == 32 && m.h.n_head_kv_default == 32);
        lfm3_tokenizer_t tok;
        assert(lfm3_tokenizer_init(&tok, &g) == 0);
        assert(tok.max_digit_chunk == 1);
        const char *p = "<|im_start|>user\nIP=203.0.113.77 CWE-798<|im_end|>";
        int32_t ids[64];
        int n = lfm3_tokenize(&tok, p, strlen(p), ids, 64, true);
        int32_t exp[] = {1, 4093, 198, 6188, 45, 34, 32, 35, 30, 32, 30, 33, 33, 35, 30, 39, 39, 340, 23342, 29, 39, 41, 40, 2};
        assert(n == 24);
        for (int i = 0; i < n; i++) assert(ids[i] == exp[i]);
        lfm3_tokenizer_free(&tok);
        gguf_close(&g);
        printf("[PASS] test_smollm2_load_and_tokenizer_parity (24/24 exact match incl. smollm \\p{N}!)\n");
    } else {
        printf("[SKIP] test_smollm2_load_and_tokenizer_parity (model not found)\n");
    }
}

int main(void) {
    test_fp16_lut();
    test_q8_kv_kernels();
    test_quant_kernels_against_real_gguf();
    test_tokenizer_parity();
    test_tool_parser();
    test_qwen3_arch_and_parity();
    test_llama32_and_qwen25_parity();
    printf("\nALL UNIT TESTS PASSED!\n");
    return 0;
}
