#include "lfm3_model.h"
#include "lfm3_lora.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX__)
#include <immintrin.h>
#define LFM3_HAVE_AVX 1
#endif

static bool is_supported_weight_type(ggml_type_t t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q4_0 ||
           t == GGML_TYPE_F32  || t == GGML_TYPE_F16;
}

static int load_weight(const gguf_file_t *g, const char *name, lfm3_weight_t *w,
                       int exp_ne0, int exp_ne1, bool required) {
    const gguf_tensor_t *t = gguf_find_tensor(g, name);
    if (!t) {
        if (required) fprintf(stderr, "[model] Missing required tensor: %s\n", name);
        memset(w, 0, sizeof(*w));
        return required ? -1 : 0;
    }
    if (!is_supported_weight_type(t->type)) {
        fprintf(stderr, "[model] Unsupported weight type %s for tensor %s\n",
                ggml_type_name(t->type), name);
        return -1;
    }
    int ne0 = (int)t->dims[0];
    int ne1 = (int)(t->n_dims >= 2 ? t->dims[1] : 1);
    if ((exp_ne0 > 0 && ne0 != exp_ne0) || (exp_ne1 > 0 && ne1 != exp_ne1)) {
        fprintf(stderr, "[model] Shape mismatch for %s: got (%d, %d), expected (%d, %d)\n",
                name, ne0, ne1, exp_ne0, exp_ne1);
        return -1;
    }
    w->data      = t->data;
    w->type      = t->type;
    w->ne0       = ne0;
    w->ne1       = ne1;
    w->row_bytes = ggml_type_row_bytes(t->type, (size_t)ne0);
    return 0;
}

static const float *load_f32_tensor(const gguf_file_t *g, const char *name, bool required) {
    const gguf_tensor_t *t = gguf_find_tensor(g, name);
    if (!t) {
        if (required) fprintf(stderr, "[model] Missing required F32 tensor: %s\n", name);
        return NULL;
    }
    if (t->type != GGML_TYPE_F32) {
        fprintf(stderr, "[model] Expected F32 for %s, got %s\n", name, ggml_type_name(t->type));
        return NULL;
    }
    return (const float *)t->data;
}

const char *lfm3_arch_name(lfm3_arch_t arch) {
    switch (arch) {
        case LFM3_ARCH_LFM3:  return "LFM3 Tri-Hybrid";
        case LFM3_ARCH_QWEN3: return "Qwen3 Dense GQA";
        case LFM3_ARCH_QWEN2: return "Qwen2.5 Dense GQA";
        case LFM3_ARCH_LLAMA: return "Llama Dense GQA";
        default:              return "Unknown";
    }
}

const char *lfm3_arch_short(lfm3_arch_t arch) {
    switch (arch) {
        case LFM3_ARCH_LFM3:  return "lfm3";
        case LFM3_ARCH_QWEN3: return "qwen3";
        case LFM3_ARCH_QWEN2: return "qwen2";
        case LFM3_ARCH_LLAMA: return "llama";
        default:              return "unk";
    }
}

const char *lfm3_chat_bos(const lfm3_model_t *m, bool llama3_fmt) {
    if (llama3_fmt) return "<|begin_of_text|>";
    return (m && m->h.arch == LFM3_ARCH_LFM3) ? "<|startoftext|>" : "";
}

const char *lfm3_chat_think_prefix(const lfm3_model_t *m, bool enable_thinking) {
    if (!m) return "";
    if (m->h.arch == LFM3_ARCH_QWEN3) {
        return enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    }
    if (m->h.arch == LFM3_ARCH_LFM3) {
        return enable_thinking ? "<think>" : "<think></think>";
    }
    return "";
}

static bool get_arch_u32(const gguf_file_t *g, const char *pfx, const char *suffix, uint32_t *out) {
    char key[128];
    snprintf(key, sizeof(key), "%s.%s", pfx, suffix);
    return gguf_get_u32(g, key, out);
}

static bool get_arch_f32(const gguf_file_t *g, const char *pfx, const char *suffix, float *out) {
    char key[128];
    snprintf(key, sizeof(key), "%s.%s", pfx, suffix);
    return gguf_get_f32(g, key, out);
}

int lfm3_model_load(lfm3_model_t *m, const gguf_file_t *g) {
    lfm3_quant_init();
    memset(m, 0, sizeof(*m));

    gguf_str_t arch;
    if (!gguf_get_str(g, "general.architecture", &arch)) {
        fprintf(stderr, "[model] Missing general.architecture\n");
        return -1;
    }

    lfm3_hparams_t *h = &m->h;
    const char *pfx = NULL;
    if (arch.len == 4 && memcmp(arch.data, "lfm3", 4) == 0) {
        h->arch = LFM3_ARCH_LFM3;
        pfx = "lfm3";
    } else if (arch.len == 5 && memcmp(arch.data, "qwen3", 5) == 0) {
        h->arch = LFM3_ARCH_QWEN3;
        pfx = "qwen3";
    } else if (arch.len == 5 && memcmp(arch.data, "qwen2", 5) == 0) {
        h->arch = LFM3_ARCH_QWEN2;
        pfx = "qwen2";
    } else if (arch.len == 5 && memcmp(arch.data, "llama", 5) == 0) {
        h->arch = LFM3_ARCH_LLAMA;
        pfx = "llama";
    } else {
        fprintf(stderr, "[model] Unsupported architecture '%.*s' (supported: lfm3, qwen3, qwen2, llama)\n",
                (int)arch.len, arch.data);
        return -1;
    }
    h->rope_neox = (h->arch != LFM3_ARCH_LLAMA);

    uint32_t u32 = 0;
    if (!get_arch_u32(g, pfx, "block_count", &u32)) return -1;
    h->n_layer = (int)u32;
    if (h->n_layer <= 0 || h->n_layer > LFM3_MAX_LAYERS) return -1;

    if (!get_arch_u32(g, pfx, "embedding_length", &u32)) return -1;
    h->n_embd = (int)u32;
    if (!get_arch_u32(g, pfx, "feed_forward_length", &u32)) return -1;
    h->n_ff = (int)u32;
    if (!get_arch_u32(g, pfx, "attention.head_count", &u32)) return -1;
    h->n_head = (int)u32;
    if (h->n_embd <= 0 || h->n_embd > 65536 || h->n_ff <= 0 || h->n_ff > 262144 ||
        h->n_head <= 0 || h->n_head > 256) return -1;

    if (!get_arch_u32(g, pfx, "attention.key_length", &u32)) u32 = (uint32_t)(h->n_embd / h->n_head);
    if (u32 == 0 || u32 > LFM3_MAX_HEAD_DIM || (u32 & 1u) != 0) return -1;
    h->head_dim = (int)u32;

    if (!get_arch_u32(g, pfx, "rope.dimension_count", &u32)) u32 = (uint32_t)h->head_dim;
    h->rope_dim = (int)u32;
    if (h->rope_dim <= 0 || h->rope_dim > h->head_dim) h->rope_dim = h->head_dim;

    if (!get_arch_u32(g, pfx, "context_length", &u32)) u32 = 32768;
    if (u32 < 64 || u32 > 1048576u) u32 = 32768;
    h->max_ctx_train = (int)u32;

    if (!get_arch_f32(g, pfx, "attention.layer_norm_rms_epsilon", &h->rms_eps)) {
        h->rms_eps = (h->arch == LFM3_ARCH_QWEN3 || h->arch == LFM3_ARCH_QWEN2) ? 1e-6f : 1e-5f;
    }
    if (!get_arch_f32(g, pfx, "rope.freq_base", &h->rope_freq_base)) {
        h->rope_freq_base = (h->arch == LFM3_ARCH_LLAMA) ? 500000.0f : 1000000.0f;
    }

    if (h->arch == LFM3_ARCH_LFM3) {
        if (!gguf_get_u32(g, "lfm3.attention.sliding_window", &u32)) u32 = 256;
        h->sliding_window = (int)u32;
        if (h->sliding_window <= 0) return -1;
        if (!gguf_get_u32(g, "lfm3.shortconv.l_cache", &u32)) u32 = 7;
        h->l_cache = (int)u32;
        if (h->l_cache < 1) return -1;
        if (!gguf_get_f32(g, "lfm3.rope.freq_base_swa", &h->rope_freq_base_swa)) h->rope_freq_base_swa = 10000.0f;

        uint32_t kv_arr[LFM3_MAX_LAYERS] = {0};
        size_t n_kv_arr = 0;
        if (!gguf_get_u32_array(g, "lfm3.attention.head_count_kv", kv_arr, LFM3_MAX_LAYERS, &n_kv_arr) ||
            (int)n_kv_arr < h->n_layer) {
            fprintf(stderr, "[model] Missing or truncated lfm3.attention.head_count_kv array\n");
            return -1;
        }
        for (int i = 0; i < h->n_layer; i++) {
            if (kv_arr[i] > (uint32_t)h->n_head) {
                fprintf(stderr, "[model] Invalid head_count_kv=%u at layer %d\n", kv_arr[i], i);
                return -1;
            }
            h->n_head_kv[i] = (int)kv_arr[i];
            h->is_recr[i]   = (kv_arr[i] == 0);
            if (kv_arr[i] > 0) {
                if (h->n_head % (int)kv_arr[i] != 0) {
                    fprintf(stderr, "[model] Invalid GQA ratio at layer %d\n", i);
                    return -1;
                }
                if ((int)kv_arr[i] > h->n_head_kv_default) h->n_head_kv_default = (int)kv_arr[i];
            }
        }

        size_t n_swa_arr = 0;
        if (!gguf_get_bool_array(g, "lfm3.attention.sliding_window_pattern", h->is_swa, LFM3_MAX_LAYERS, &n_swa_arr) ||
            (int)n_swa_arr < h->n_layer) {
            fprintf(stderr, "[model] Missing or truncated lfm3.attention.sliding_window_pattern\n");
            return -1;
        }
    } else {
        /* Dense GQA Transformer (Qwen3, Qwen2.5, Llama-3.2 / SmolLM2) */
        h->sliding_window     = 0;
        h->l_cache            = 1;
        h->rope_freq_base_swa = h->rope_freq_base;

        uint32_t kv_scalar = 0;
        if (!get_arch_u32(g, pfx, "attention.head_count_kv", &kv_scalar) ||
            kv_scalar == 0 || kv_scalar > (uint32_t)h->n_head) {
            kv_scalar = (uint32_t)h->n_head; /* MHA fallback if head_count_kv absent */
        }
        if (h->n_head % (int)kv_scalar != 0) {
            fprintf(stderr, "[model] Invalid %s GQA ratio (%d / %u)\n", pfx, h->n_head, kv_scalar);
            return -1;
        }
        h->n_head_kv_default = (int)kv_scalar;
        for (int i = 0; i < h->n_layer; i++) {
            h->n_head_kv[i] = (int)kv_scalar;
            h->is_recr[i]   = false;
            h->is_swa[i]    = false;
        }
    }

    if (load_weight(g, "token_embd.weight", &m->tok_embd, h->n_embd, 0, true) != 0) return -1;
    h->n_vocab = m->tok_embd.ne1;

    m->output_norm = load_f32_tensor(g, "output_norm.weight", true);
    if (!m->output_norm) return -1;

    if (load_weight(g, "output.weight", &m->output_weight, h->n_embd, h->n_vocab, false) != 0) {
        return -1;
    }
    if (m->output_weight.data == NULL) {
        m->output_weight = m->tok_embd;
    }

    m->rope_freqs = load_f32_tensor(g, "rope_freqs.weight", false);

    int q_dim = h->n_head * h->head_dim;
    char tname[128];
    for (int i = 0; i < h->n_layer; i++) {
        lfm3_layer_t *L = &m->layers[i];
        L->is_recr = h->is_recr[i];
        L->is_swa  = h->is_swa[i];

        snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", i);
        L->attn_norm = load_f32_tensor(g, tname, true);
        snprintf(tname, sizeof(tname), "blk.%d.post_attention_norm.weight", i);
        L->post_attention_norm = load_f32_tensor(g, tname, false);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", i);
        L->ffn_norm = load_f32_tensor(g, tname, true);
        snprintf(tname, sizeof(tname), "blk.%d.post_ffw_norm.weight", i);
        L->post_ffw_norm = load_f32_tensor(g, tname, false);

        if (!L->attn_norm || !L->ffn_norm) return -1;

        snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", i);
        if (load_weight(g, tname, &L->ffn_gate, h->n_embd, h->n_ff, true) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", i);
        if (load_weight(g, tname, &L->ffn_up, h->n_embd, h->n_ff, true) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", i);
        if (load_weight(g, tname, &L->ffn_down, h->n_ff, h->n_embd, true) != 0) return -1;

        if (L->is_recr) {
            snprintf(tname, sizeof(tname), "blk.%d.shortconv.conv.weight", i);
            L->sc_conv = load_f32_tensor(g, tname, true);
            if (!L->sc_conv) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.shortconv.in_proj.weight", i);
            if (load_weight(g, tname, &L->sc_in_proj, h->n_embd, 3 * h->n_embd, true) != 0) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.shortconv.out_proj.weight", i);
            if (load_weight(g, tname, &L->sc_out_proj, h->n_embd, h->n_embd, true) != 0) return -1;
        } else {
            int kv_dim = h->n_head_kv[i] * h->head_dim;
            bool need_qknorm = (h->arch == LFM3_ARCH_LFM3 || h->arch == LFM3_ARCH_QWEN3);
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", i);
            L->attn_q_norm = load_f32_tensor(g, tname, need_qknorm);
            snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", i);
            L->attn_k_norm = load_f32_tensor(g, tname, need_qknorm);
            if (need_qknorm && (!L->attn_q_norm || !L->attn_k_norm)) return -1;

            /* Optional Q/K/V biases (Qwen2 / Qwen2.5) */
            snprintf(tname, sizeof(tname), "blk.%d.attn_q.bias", i);
            L->bq = load_f32_tensor(g, tname, false);
            snprintf(tname, sizeof(tname), "blk.%d.attn_k.bias", i);
            L->bk = load_f32_tensor(g, tname, false);
            snprintf(tname, sizeof(tname), "blk.%d.attn_v.bias", i);
            L->bv = load_f32_tensor(g, tname, false);

            snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", i);
            if (load_weight(g, tname, &L->wq, h->n_embd, q_dim, true) != 0) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", i);
            if (load_weight(g, tname, &L->wk, h->n_embd, kv_dim, true) != 0) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", i);
            if (load_weight(g, tname, &L->wv, h->n_embd, kv_dim, true) != 0) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", i);
            if (load_weight(g, tname, &L->wo, q_dim, h->n_embd, true) != 0) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_gate.weight", i);
            if (load_weight(g, tname, &L->wgate, h->n_embd, h->n_head, h->arch == LFM3_ARCH_LFM3) != 0) return -1;
        }
    }
    return 0;
}

static void *aligned_calloc(size_t bytes, size_t *counter) {
    size_t sz = (bytes + 63) & ~(size_t)63;
    if (sz == 0) sz = 64;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, sz) != 0) return NULL;
    memset(ptr, 0, sz);
    if (counter) *counter += sz;
    return ptr;
}

int lfm3_ctx_init(lfm3_ctx_t *ctx, const lfm3_model_t *m, int max_ctx, int n_threads, bool kv_q8) {
    memset(ctx, 0, sizeof(*ctx));
    const lfm3_hparams_t *h = &m->h;
    if (max_ctx > h->max_ctx_train) max_ctx = h->max_ctx_train;
    if (max_ctx < 64) max_ctx = 64;
    if (n_threads < 1) n_threads = 1;

    ctx->max_ctx   = max_ctx;
    ctx->pos       = 0;
    ctx->n_threads = n_threads;
    ctx->kv_q8     = kv_q8 && (h->head_dim <= LFM3_MAX_HEAD_DIM) && ((h->head_dim % QK8_0) == 0);
    ctx->pool      = lfm3_pool_create(n_threads);
    if (!ctx->pool) return -1;

    size_t sb = 0;
    int d_conv = h->l_cache - 1;
    int max_kv_dim = h->n_head_kv_default * h->head_dim;
    int q_dim = h->n_head * h->head_dim;

    for (int i = 0; i < h->n_layer; i++) {
        if (h->is_recr[i]) {
            if (d_conv > 0) {
                ctx->conv_state[i] = (float *)aligned_calloc((size_t)h->n_embd * (size_t)d_conv * sizeof(float), &sb);
                if (!ctx->conv_state[i]) goto oom;
            }
        } else {
            /* P0 fix: SWA ring buffer needs sliding_window + LFM3_MAX_BATCH slots so batched prefill
             * never overwrites historical KV slots still required by earlier tokens in the same batch! */
            int cap = h->is_swa[i] ? (h->sliding_window + LFM3_MAX_BATCH) : max_ctx;
            int layer_kv_dim = h->n_head_kv[i] * h->head_dim;
            ctx->kv_cap[i] = cap;
            if (ctx->kv_q8) {
                size_t n_blocks = (size_t)cap * (size_t)(layer_kv_dim / QK8_0);
                ctx->k_cache_q8[i] = (block_q8_0 *)aligned_calloc(n_blocks * sizeof(block_q8_0), &sb);
                ctx->v_cache_q8[i] = (block_q8_0 *)aligned_calloc(n_blocks * sizeof(block_q8_0), &sb);
                if (!ctx->k_cache_q8[i] || !ctx->v_cache_q8[i]) goto oom;
            } else {
                ctx->k_cache[i] = (ggml_fp16_t *)aligned_calloc((size_t)cap * (size_t)layer_kv_dim * sizeof(ggml_fp16_t), &sb);
                ctx->v_cache[i] = (ggml_fp16_t *)aligned_calloc((size_t)cap * (size_t)layer_kv_dim * sizeof(ggml_fp16_t), &sb);
                if (!ctx->k_cache[i] || !ctx->v_cache[i]) goto oom;
            }
        }
    }

    int half_d = h->head_dim / 2;
    int half_rope = h->rope_dim / 2;
    ctx->rope_inv_full = (float *)aligned_calloc((size_t)half_d * sizeof(float), &sb);
    ctx->rope_inv_swa  = (float *)aligned_calloc((size_t)half_d * sizeof(float), &sb);
    if (!ctx->rope_inv_full || !ctx->rope_inv_swa) goto oom;

    for (int i = 0; i < half_d; i++) {
        if (i >= half_rope) {
            ctx->rope_inv_full[i] = 0.0f;
            ctx->rope_inv_swa[i]  = 0.0f;
            continue;
        }
        float exponent = -2.0f * (float)i / (float)h->rope_dim;
        float f_full = powf(h->rope_freq_base, exponent);
        /* Exact fast-skip for partial RoPE (rope_freqs >= 1e20 means unrotated dims) */
        if (m->rope_freqs) {
            f_full = (m->rope_freqs[i] > 1e20f) ? 0.0f : (f_full / m->rope_freqs[i]);
        }
        ctx->rope_inv_full[i] = f_full;
        ctx->rope_inv_swa[i]  = powf(h->rope_freq_base_swa, exponent);
    }

    int B = LFM3_MAX_BATCH;
    int xb2_dim = q_dim > h->n_embd ? q_dim : h->n_embd;
    int max_k = h->n_ff > xb2_dim ? h->n_ff : xb2_dim;
    ctx->x           = (float *)aligned_calloc((size_t)B * (size_t)h->n_embd * sizeof(float), &sb);
    ctx->xb          = (float *)aligned_calloc((size_t)B * (size_t)h->n_embd * sizeof(float), &sb);
    ctx->xb2         = (float *)aligned_calloc((size_t)B * (size_t)xb2_dim   * sizeof(float), &sb);
    ctx->bcx         = (float *)aligned_calloc((size_t)B * 3 * (size_t)h->n_embd * sizeof(float), &sb);
    ctx->q           = (float *)aligned_calloc((size_t)B * (size_t)q_dim * sizeof(float), &sb);
    ctx->k           = (float *)aligned_calloc((size_t)B * (size_t)max_kv_dim * sizeof(float), &sb);
    ctx->v           = (float *)aligned_calloc((size_t)B * (size_t)max_kv_dim * sizeof(float), &sb);
    ctx->gate        = (float *)aligned_calloc((size_t)B * (size_t)h->n_head * sizeof(float), &sb);
    ctx->attn_scores = (float *)aligned_calloc((size_t)h->n_head * (size_t)max_ctx * sizeof(float), &sb);
    ctx->hb          = (float *)aligned_calloc((size_t)B * (size_t)h->n_ff * sizeof(float), &sb);
    ctx->logits      = (float *)aligned_calloc((size_t)h->n_vocab * sizeof(float), &sb);

    ctx->act_q8_K = (block_q8_K *)aligned_calloc((size_t)B * (size_t)((max_k + QK_K - 1) / QK_K) * sizeof(block_q8_K), &sb);
    ctx->act_q8_0 = (block_q8_0_fast *)aligned_calloc((size_t)B * (size_t)((max_k + QK8_0 - 1) / QK8_0) * sizeof(block_q8_0_fast), &sb);
    ctx->token_history = (int32_t *)aligned_calloc((size_t)max_ctx * sizeof(int32_t), &sb);

    if (!ctx->x || !ctx->xb || !ctx->xb2 || !ctx->bcx || !ctx->q || !ctx->k || !ctx->v ||
        !ctx->gate || !ctx->attn_scores || !ctx->hb || !ctx->logits ||
        !ctx->act_q8_K || !ctx->act_q8_0 || !ctx->token_history) {
        goto oom;
    }

    ctx->token_history_len = 0;
    ctx->state_bytes = sb;
    return 0;

oom:
    fprintf(stderr, "[model] Out of memory allocating context (max_ctx=%d)\n", max_ctx);
    lfm3_ctx_free(ctx);
    return -1;
}

static void ckpt_free(lfm3_ckpt_t *ck) {
    if (!ck) return;
    free(ck->tokens);
    for (int i = 0; i < LFM3_MAX_LAYERS; i++) {
        free(ck->conv_state[i]);
        free(ck->swa_k[i]);
        free(ck->swa_v[i]);
        free(ck->swa_k_q8[i]);
        free(ck->swa_v_q8[i]);
    }
    memset(ck, 0, sizeof(*ck));
}

void lfm3_ctx_clear_checkpoints(lfm3_ctx_t *ctx) {
    if (!ctx) return;
    for (int s = 0; s < LFM3_MAX_CKPTS; s++) {
        ctx->ckpts[s].valid = false;
        ctx->ckpts[s].pos   = 0;
    }
}

void lfm3_ctx_free(lfm3_ctx_t *ctx) {
    if (!ctx) return;
    lfm3_pool_destroy(ctx->pool);
    for (int s = 0; s < LFM3_MAX_CKPTS; s++) {
        ckpt_free(&ctx->ckpts[s]);
    }
    for (int i = 0; i < LFM3_MAX_LAYERS; i++) {
        free(ctx->conv_state[i]);
        free(ctx->k_cache[i]);
        free(ctx->v_cache[i]);
        free(ctx->k_cache_q8[i]);
        free(ctx->v_cache_q8[i]);
    }
    free(ctx->rope_inv_full);
    free(ctx->rope_inv_swa);
    free(ctx->x);
    free(ctx->xb);
    free(ctx->xb2);
    free(ctx->bcx);
    free(ctx->q);
    free(ctx->k);
    free(ctx->v);
    free(ctx->gate);
    free(ctx->attn_scores);
    free(ctx->hb);
    free(ctx->logits);
    free(ctx->act_q8_K);
    free(ctx->act_q8_0);
    free(ctx->token_history);
    memset(ctx, 0, sizeof(*ctx));
}

void lfm3_ctx_reset(lfm3_ctx_t *ctx, const lfm3_model_t *m) {
    const lfm3_hparams_t *h = &m->h;
    int d_conv = h->l_cache - 1;
    for (int i = 0; i < h->n_layer; i++) {
        if (h->is_recr[i] && ctx->conv_state[i] && d_conv > 0) {
            memset(ctx->conv_state[i], 0, (size_t)h->n_embd * (size_t)d_conv * sizeof(float));
        }
    }
    ctx->pos = 0;
    ctx->token_history_len = 0;
    lfm3_ctx_clear_checkpoints(ctx);
}

void lfm3_ctx_set_lora(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_lora_t *lora) {
    if (!ctx) return;
    if (ctx->lora != lora) {
        ctx->lora = lora;
        if (m) lfm3_ctx_reset(ctx, m);
        else lfm3_ctx_clear_checkpoints(ctx);
    }
}

static bool model_has_mutable_state(const lfm3_model_t *m) {
    for (int i = 0; i < m->h.n_layer; i++) {
        if (m->h.is_recr[i] || m->h.is_swa[i]) return true;
    }
    return false;
}

int lfm3_ctx_save_checkpoint(lfm3_ctx_t *ctx, const lfm3_model_t *m, int slot) {
    if (!ctx || !m || slot < 0 || slot >= LFM3_MAX_CKPTS) return -1;
    if (ctx->pos <= 0 || ctx->token_history_len != ctx->pos) return -1;

    /* Dense GQA models roll back to any LCP in O(1) without needing snapshots */
    if (!model_has_mutable_state(m)) return 0;

    lfm3_ckpt_t *ck = &ctx->ckpts[slot];
    const lfm3_hparams_t *h = &m->h;
    int d_conv = h->l_cache - 1;

    if (!ck->tokens) {
        ck->tokens = (int32_t *)malloc((size_t)ctx->max_ctx * sizeof(int32_t));
        if (!ck->tokens) return -1;
    }
    memcpy(ck->tokens, ctx->token_history, (size_t)ctx->pos * sizeof(int32_t));

    for (int i = 0; i < h->n_layer; i++) {
        if (h->is_recr[i] && d_conv > 0 && ctx->conv_state[i]) {
            size_t bytes = (size_t)h->n_embd * (size_t)d_conv * sizeof(float);
            if (!ck->conv_state[i]) {
                ck->conv_state[i] = (float *)aligned_calloc(bytes, NULL);
                if (!ck->conv_state[i]) { ck->valid = false; return -1; }
            }
            memcpy(ck->conv_state[i], ctx->conv_state[i], bytes);
        } else if (h->is_swa[i]) {
            int cap = ctx->kv_cap[i];
            int layer_kv_dim = h->n_head_kv[i] * h->head_dim;
            if (ctx->kv_q8) {
                size_t bytes = (size_t)cap * (size_t)(layer_kv_dim / QK8_0) * sizeof(block_q8_0);
                if (!ck->swa_k_q8[i]) {
                    ck->swa_k_q8[i] = (block_q8_0 *)aligned_calloc(bytes, NULL);
                    ck->swa_v_q8[i] = (block_q8_0 *)aligned_calloc(bytes, NULL);
                    if (!ck->swa_k_q8[i] || !ck->swa_v_q8[i]) { ck->valid = false; return -1; }
                }
                memcpy(ck->swa_k_q8[i], ctx->k_cache_q8[i], bytes);
                memcpy(ck->swa_v_q8[i], ctx->v_cache_q8[i], bytes);
            } else {
                size_t bytes = (size_t)cap * (size_t)layer_kv_dim * sizeof(ggml_fp16_t);
                if (!ck->swa_k[i]) {
                    ck->swa_k[i] = (ggml_fp16_t *)aligned_calloc(bytes, NULL);
                    ck->swa_v[i] = (ggml_fp16_t *)aligned_calloc(bytes, NULL);
                    if (!ck->swa_k[i] || !ck->swa_v[i]) { ck->valid = false; return -1; }
                }
                memcpy(ck->swa_k[i], ctx->k_cache[i], bytes);
                memcpy(ck->swa_v[i], ctx->v_cache[i], bytes);
            }
        }
    }

    ck->pos   = ctx->pos;
    ck->valid = true;
    return 0;
}

static void ckpt_restore(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_ckpt_t *ck) {
    const lfm3_hparams_t *h = &m->h;
    int d_conv = h->l_cache - 1;
    for (int i = 0; i < h->n_layer; i++) {
        if (h->is_recr[i] && d_conv > 0 && ctx->conv_state[i] && ck->conv_state[i]) {
            size_t bytes = (size_t)h->n_embd * (size_t)d_conv * sizeof(float);
            memcpy(ctx->conv_state[i], ck->conv_state[i], bytes);
        } else if (h->is_swa[i]) {
            int cap = ctx->kv_cap[i];
            int layer_kv_dim = h->n_head_kv[i] * h->head_dim;
            if (ctx->kv_q8 && ck->swa_k_q8[i] && ck->swa_v_q8[i]) {
                size_t bytes = (size_t)cap * (size_t)(layer_kv_dim / QK8_0) * sizeof(block_q8_0);
                memcpy(ctx->k_cache_q8[i], ck->swa_k_q8[i], bytes);
                memcpy(ctx->v_cache_q8[i], ck->swa_v_q8[i], bytes);
            } else if (!ctx->kv_q8 && ck->swa_k[i] && ck->swa_v[i]) {
                size_t bytes = (size_t)cap * (size_t)layer_kv_dim * sizeof(ggml_fp16_t);
                memcpy(ctx->k_cache[i], ck->swa_k[i], bytes);
                memcpy(ctx->v_cache[i], ck->swa_v[i], bytes);
            }
        }
    }
    memcpy(ctx->token_history, ck->tokens, (size_t)ck->pos * sizeof(int32_t));
    ctx->pos = ck->pos;
    ctx->token_history_len = ck->pos;
}

int lfm3_ctx_prepare_prefix(lfm3_ctx_t *ctx, const lfm3_model_t *m,
                            const int32_t *tokens, int n_tokens) {
    if (!ctx || !m || !tokens || n_tokens <= 0) return 0;

    /* Compute longest common prefix with current live context */
    int max_cmp = (ctx->token_history_len == ctx->pos && ctx->pos > 0) ? ctx->pos : 0;
    if (max_cmp > n_tokens) max_cmp = n_tokens;
    int lcp = 0;
    while (lcp < max_cmp && ctx->token_history[lcp] == tokens[lcp]) lcp++;

    /* Always leave at least 1 token to forward so fresh logits are computed */
    int max_reuse = n_tokens - 1;
    if (max_reuse <= 0) {
        lfm3_ctx_reset(ctx, m);
        return 0;
    }

    /* Fast path 1: Dense GQA (Qwen3 / Qwen2.5 / Llama) — arbitrary O(1) LCP rollback! */
    if (!model_has_mutable_state(m)) {
        int keep = lcp < max_reuse ? lcp : max_reuse;
        ctx->pos = keep;
        ctx->token_history_len = keep;
        return keep;
    }

    /* Fast path 2: Hybrid (LFM3) exact full match — continue directly from current state */
    if (ctx->pos > 0 && ctx->pos <= max_reuse && lcp == ctx->pos) {
        return ctx->pos;
    }

    /* Fast path 3: Hybrid (LFM3) checkpoint restore — pick deepest valid checkpoint <= max_reuse
     * whose saved token prefix matches `tokens[0..ck->pos]`. FullAttn KV slots 0..ck->pos-1 are
     * untouched because all checkpoints > best_pos are invalidated on rollback! */
    int best_slot = -1;
    int best_pos  = 0;
    for (int s = 0; s < LFM3_MAX_CKPTS; s++) {
        const lfm3_ckpt_t *ck = &ctx->ckpts[s];
        if (!ck->valid || ck->pos <= 0 || ck->pos > max_reuse) continue;
        if (ck->pos > best_pos && memcmp(ck->tokens, tokens, (size_t)ck->pos * sizeof(int32_t)) == 0) {
            best_pos  = ck->pos;
            best_slot = s;
        }
    }

    if (best_slot >= 0) {
        /* Invalidate any checkpoint deeper than best_pos because FullAttn KV >= best_pos will be overwritten */
        for (int s = 0; s < LFM3_MAX_CKPTS; s++) {
            if (ctx->ckpts[s].valid && ctx->ckpts[s].pos > best_pos) {
                ctx->ckpts[s].valid = false;
                ctx->ckpts[s].pos   = 0;
            }
        }
        ckpt_restore(ctx, m, &ctx->ckpts[best_slot]);
        return best_pos;
    }

    lfm3_ctx_reset(ctx, m);
    return 0;
}

/* ==================== Core Math Primitives ==================== */

static void rms_norm(float *out, const float *x, const float * restrict w, int n, float eps) {
    float ss = lfm3_vec_dot_f32(n, x, x);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    int i = 0;
#ifdef LFM3_HAVE_AVX
    __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
#endif
    for (; i < n; i++) out[i] = x[i] * inv * w[i];
}

/* Fused post-RMSNorm + residual add: dst[i] += rms_norm(src, w)[i] */
static void rms_norm_add(float * restrict dst, const float * restrict src, const float * restrict w, int n, float eps) {
    if (!w) {
        int i = 0;
#ifdef LFM3_HAVE_AVX
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
        }
#endif
        for (; i < n; i++) dst[i] += src[i];
        return;
    }
    float ss = lfm3_vec_dot_f32(n, src, src);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    int i = 0;
#ifdef LFM3_HAVE_AVX
    __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) {
        __m256 vs = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i), vinv), _mm256_loadu_ps(w + i));
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), vs));
    }
#endif
    for (; i < n; i++) dst[i] += src[i] * inv * w[i];
}

static inline void apply_rope_neox(float *head, int head_dim, int pos, const float *inv_freq) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        float f = inv_freq[i];
        if (f == 0.0f) continue; /* Fires on upper 32 pairs of LFM3 Full Attn! */
        float theta = (float)pos * f;
        float c = cosf(theta);
        float s = sinf(theta);
        float x0 = head[i];
        float x1 = head[i + half];
        head[i]        = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

/* Standard paired (2i, 2i+1) RoPE for Llama-3.2 / SmolLM2 */
static inline void apply_rope_norm(float *head, int head_dim, int pos, const float *inv_freq) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        float f = inv_freq[i];
        if (f == 0.0f) continue;
        float theta = (float)pos * f;
        float c = cosf(theta);
        float s = sinf(theta);
        float x0 = head[2 * i];
        float x1 = head[2 * i + 1];
        head[2 * i]     = x0 * c - x1 * s;
        head[2 * i + 1] = x0 * s + x1 * c;
    }
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* ==================== Quantized Activation Prep + Parallel GEMV / GEMM ==================== */

static inline bool weight_uses_q8_K(ggml_type_t t) {
    return (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K);
}

static void quantize_activations(lfm3_ctx_t *ctx, const float *src, int k, int B, bool need_q8k, bool need_q80) {
    int nb_k = k / QK_K;
    int nb_0 = k / QK8_0;
    for (int b = 0; b < B; b++) {
        if (need_q8k) lfm3_quantize_row_q8_K(src + b * k, ctx->act_q8_K + b * nb_k, k);
        if (need_q80) lfm3_quantize_row_q8_0(src + b * k, ctx->act_q8_0 + b * nb_0, k);
    }
}

static inline float dot_row_generic(const lfm3_weight_t *w, const void *wrow,
                                    const float *act_f32, const block_q8_K *act_q8k, const block_q8_0_fast *act_q80) {
    switch (w->type) {
        case GGML_TYPE_Q4_K: return lfm3_vec_dot_q4_K_q8_K(w->ne0, wrow, act_q8k);
        case GGML_TYPE_Q6_K: return lfm3_vec_dot_q6_K_q8_K(w->ne0, wrow, act_q8k);
        case GGML_TYPE_Q4_0: return lfm3_vec_dot_q4_0_q8_0(w->ne0, wrow, act_q80);
        case GGML_TYPE_F32:  return lfm3_vec_dot_f32(w->ne0, (const float *)wrow, act_f32);
        case GGML_TYPE_F16:  return lfm3_vec_dot_f16_f32(w->ne0, (const ggml_fp16_t *)wrow, act_f32);
        default:             return 0.0f;
    }
}

static inline void dot_row_batch_generic(const lfm3_weight_t *w, const void *wrow,
                                         const float *act_f32, const block_q8_K *act_q8k,
                                         const block_q8_0_fast *act_q80, int B, float *tmp) {
    int ne0 = w->ne0;
    switch (w->type) {
        case GGML_TYPE_Q4_K: lfm3_vec_dot_q4_K_q8_K_batch(ne0, wrow, act_q8k, ne0 / QK_K, B, tmp); break;
        case GGML_TYPE_Q6_K: lfm3_vec_dot_q6_K_q8_K_batch(ne0, wrow, act_q8k, ne0 / QK_K, B, tmp); break;
        case GGML_TYPE_Q4_0: lfm3_vec_dot_q4_0_q8_0_batch(ne0, wrow, act_q80, ne0 / QK8_0, B, tmp); break;
        case GGML_TYPE_F32:
            for (int b = 0; b < B; b++) tmp[b] = lfm3_vec_dot_f32(ne0, (const float *)wrow, act_f32 + b * ne0);
            break;
        case GGML_TYPE_F16:
            for (int b = 0; b < B; b++) tmp[b] = lfm3_vec_dot_f16_f32(ne0, (const ggml_fp16_t *)wrow, act_f32 + b * ne0);
            break;
        default:
            for (int b = 0; b < B; b++) tmp[b] = 0.0f;
            break;
    }
}

typedef struct {
    const lfm3_weight_t   *w;
    const float           *act_f32;
    const block_q8_K      *act_q8k;
    const block_q8_0_fast *act_q80;
    float                 *out;
    int                    B;
} matmul_job_t;

static void matmul_worker(int tid, int n_threads, void *arg) {
    const matmul_job_t *j = (const matmul_job_t *)arg;
    const lfm3_weight_t *w = j->w;
    const int ne0 = w->ne0;
    const int ne1 = w->ne1;
    const int B   = j->B;

    int chunk = ((ne1 + n_threads - 1) / n_threads + 1) & ~1;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= ne1) return;
    if (r1 > ne1) r1 = ne1;

    const uint8_t *base = (const uint8_t *)w->data;
    const size_t rb = w->row_bytes;

    if (B == 1) {
        int r = r0;
        if (w->type == GGML_TYPE_Q4_K) {
            for (; r + 1 < r1; r += 2) {
                #ifdef LFM3_HAVE_AVX
                if (r + 4 < r1) _mm_prefetch((const char *)(base + (size_t)(r + 4) * rb), _MM_HINT_T0);
                #endif
                lfm3_vec_dot_q4_K_q8_K_2row(ne0, base + (size_t)r * rb, base + (size_t)(r + 1) * rb,
                                            j->act_q8k, &j->out[r], &j->out[r + 1]);
            }
            for (; r < r1; r++) j->out[r] = lfm3_vec_dot_q4_K_q8_K(ne0, base + (size_t)r * rb, j->act_q8k);
        } else if (w->type == GGML_TYPE_Q6_K) {
            for (; r + 1 < r1; r += 2) {
                #ifdef LFM3_HAVE_AVX
                if (r + 4 < r1) _mm_prefetch((const char *)(base + (size_t)(r + 4) * rb), _MM_HINT_T0);
                #endif
                lfm3_vec_dot_q6_K_q8_K_2row(ne0, base + (size_t)r * rb, base + (size_t)(r + 1) * rb,
                                            j->act_q8k, &j->out[r], &j->out[r + 1]);
            }
            for (; r < r1; r++) j->out[r] = lfm3_vec_dot_q6_K_q8_K(ne0, base + (size_t)r * rb, j->act_q8k);
        } else if (w->type == GGML_TYPE_Q4_0) {
            for (; r + 1 < r1; r += 2) {
                #ifdef LFM3_HAVE_AVX
                if (r + 4 < r1) _mm_prefetch((const char *)(base + (size_t)(r + 4) * rb), _MM_HINT_T0);
                #endif
                lfm3_vec_dot_q4_0_q8_0_2row(ne0, base + (size_t)r * rb, base + (size_t)(r + 1) * rb,
                                            j->act_q80, &j->out[r], &j->out[r + 1]);
            }
            for (; r < r1; r++) j->out[r] = lfm3_vec_dot_q4_0_q8_0(ne0, base + (size_t)r * rb, j->act_q80);
        } else {
            for (; r < r1; r++) {
                j->out[r] = dot_row_generic(w, base + (size_t)r * rb, j->act_f32, j->act_q8k, j->act_q80);
            }
        }
    } else {
        float tmp[LFM3_MAX_BATCH];
        for (int r = r0; r < r1; r++) {
            #ifdef LFM3_HAVE_AVX
            if (r + 2 < r1) _mm_prefetch((const char *)(base + (size_t)(r + 2) * rb), _MM_HINT_T0);
            #endif
            dot_row_batch_generic(w, base + (size_t)r * rb, j->act_f32, j->act_q8k, j->act_q80, B, tmp);
            for (int b = 0; b < B; b++) j->out[b * ne1 + r] = tmp[b];
        }
    }
}

static void run_matmul(lfm3_ctx_t *ctx, const lfm3_weight_t *w, const float *act_f32, float *out, int B) {
    matmul_job_t job = { w, act_f32, ctx->act_q8_K, ctx->act_q8_0, out, B };
    lfm3_pool_run(ctx->pool, matmul_worker, &job);
}

/* Fused Q + K + V + AttnGate in ONE parallel dispatch */
typedef struct {
    const lfm3_weight_t   *wq, *wk, *wv, *wg;
    const float           *act_f32;
    const block_q8_K      *act_q8k;
    const block_q8_0_fast *act_q80;
    float                 *out_q, *out_k, *out_v, *out_g;
    int                    B;
} qkvg_job_t;

static void matmul_slice(const lfm3_weight_t *w, const float *act_f32,
                         const block_q8_K *act_q8k, const block_q8_0_fast *act_q80,
                         float *out, int B, int tid, int n_threads) {
    matmul_job_t j = { w, act_f32, act_q8k, act_q80, out, B };
    matmul_worker(tid, n_threads, &j);
}

static void qkvg_worker(int tid, int n_threads, void *arg) {
    const qkvg_job_t *j = (const qkvg_job_t *)arg;
    matmul_slice(j->wq, j->act_f32, j->act_q8k, j->act_q80, j->out_q, j->B, tid, n_threads);
    matmul_slice(j->wk, j->act_f32, j->act_q8k, j->act_q80, j->out_k, j->B, tid, n_threads);
    matmul_slice(j->wv, j->act_f32, j->act_q8k, j->act_q80, j->out_v, j->B, tid, n_threads);
    if (j->wg && j->wg->data) {
        matmul_slice(j->wg, j->act_f32, j->act_q8k, j->act_q80, j->out_g, j->B, tid, n_threads);
    }
}

/* Fused FFN Gate + Up + SiLU in ONE parallel dispatch (with exact pre-SiLU LoRA support) */
typedef struct {
    const lfm3_weight_t    *w_gate;
    const lfm3_weight_t    *w_up;
    const float            *act_f32;
    const block_q8_K       *act_q8k;
    const block_q8_0_fast  *act_q80;
    float                  *out;
    int                     B;
    const lfm3_lora_pair_t *lg;
    const lfm3_lora_pair_t *lu;
    const float            *hg;
    const float            *hu;
    float                   sg;
    float                   su;
} ffn_fused_job_t;

static void ffn_fused_worker(int tid, int n_threads, void *arg) {
    const ffn_fused_job_t *j = (const ffn_fused_job_t *)arg;
    const lfm3_weight_t *wg = j->w_gate;
    const lfm3_weight_t *wu = j->w_up;
    const int ne0 = wg->ne0;
    const int ne1 = wg->ne1;
    const int B   = j->B;

    int chunk = ((ne1 + n_threads - 1) / n_threads + 1) & ~1;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= ne1) return;
    if (r1 > ne1) r1 = ne1;

    const uint8_t *bg = (const uint8_t *)wg->data;
    const uint8_t *bu = (const uint8_t *)wu->data;
    const size_t rbg  = wg->row_bytes;
    const size_t rbu  = wu->row_bytes;

    if (B == 1) {
        if (wg->type == GGML_TYPE_Q4_K && wu->type == GGML_TYPE_Q4_K) {
            for (int r = r0; r < r1; r++) {
                float gv, uv;
                lfm3_vec_dot_q4_K_q8_K_2row(ne0, bg + (size_t)r * rbg, bu + (size_t)r * rbu,
                                            j->act_q8k, &gv, &uv);
                if (j->lg) gv += lfm3_lora_dot_b_row(j->lg, r, j->hg, j->sg);
                if (j->lu) uv += lfm3_lora_dot_b_row(j->lu, r, j->hu, j->su);
                j->out[r] = silu_f32(gv) * uv;
            }
        } else if (wg->type == GGML_TYPE_Q4_0 && wu->type == GGML_TYPE_Q4_0) {
            for (int r = r0; r < r1; r++) {
                float gv, uv;
                lfm3_vec_dot_q4_0_q8_0_2row(ne0, bg + (size_t)r * rbg, bu + (size_t)r * rbu,
                                            j->act_q80, &gv, &uv);
                if (j->lg) gv += lfm3_lora_dot_b_row(j->lg, r, j->hg, j->sg);
                if (j->lu) uv += lfm3_lora_dot_b_row(j->lu, r, j->hu, j->su);
                j->out[r] = silu_f32(gv) * uv;
            }
        } else {
            for (int r = r0; r < r1; r++) {
                float gv = dot_row_generic(wg, bg + (size_t)r * rbg, j->act_f32, j->act_q8k, j->act_q80);
                float uv = dot_row_generic(wu, bu + (size_t)r * rbu, j->act_f32, j->act_q8k, j->act_q80);
                if (j->lg) gv += lfm3_lora_dot_b_row(j->lg, r, j->hg, j->sg);
                if (j->lu) uv += lfm3_lora_dot_b_row(j->lu, r, j->hu, j->su);
                j->out[r] = silu_f32(gv) * uv;
            }
        }
    } else {
        float tg[LFM3_MAX_BATCH], tu[LFM3_MAX_BATCH];
        for (int r = r0; r < r1; r++) {
            dot_row_batch_generic(wg, bg + (size_t)r * rbg, j->act_f32, j->act_q8k, j->act_q80, B, tg);
            dot_row_batch_generic(wu, bu + (size_t)r * rbu, j->act_f32, j->act_q8k, j->act_q80, B, tu);
            for (int b = 0; b < B; b++) {
                float gv = tg[b];
                float uv = tu[b];
                if (j->lg) gv += lfm3_lora_dot_b_row(j->lg, r, j->hg + (size_t)b * (size_t)j->lg->rank, j->sg);
                if (j->lu) uv += lfm3_lora_dot_b_row(j->lu, r, j->hu + (size_t)b * (size_t)j->lu->rank, j->su);
                j->out[b * ne1 + r] = silu_f32(gv) * uv;
            }
        }
    }
}

/* ==================== Attention Computation (Parallel across Q heads) ==================== */

typedef struct {
    lfm3_ctx_t         *ctx;
    const lfm3_model_t *m;
    int                 il;
    int                 start_pos;
    int                 B;
} attn_job_t;

static void attn_worker(int tid, int n_threads, void *arg) {
    const attn_job_t *j = (const attn_job_t *)arg;
    lfm3_ctx_t *ctx = j->ctx;
    const lfm3_hparams_t *h = &j->m->h;
    const int il       = j->il;
    const int n_head   = h->n_head;
    const int n_kv     = h->n_head_kv[il];
    const int hd       = h->head_dim;
    const int kv_dim   = n_kv * hd;
    const int q_dim    = n_head * hd;
    const int kv_ratio = n_head / n_kv;
    const int kv_cap   = ctx->kv_cap[il];
    const bool is_swa  = h->is_swa[il];
    const int swa_win  = h->sliding_window;
    const float scale  = 1.0f / sqrtf((float)hd);

    const bool has_gate = (j->m->layers[il].wgate.data != NULL);
    const ggml_fp16_t *k_cache    = ctx->k_cache[il];
    const ggml_fp16_t *v_cache    = ctx->v_cache[il];
    const block_q8_0  *k_cache_q8 = ctx->k_cache_q8[il];
    const block_q8_0  *v_cache_q8 = ctx->v_cache_q8[il];
    const int hd_blks = hd / QK8_0;
    const int kv_blks = kv_dim / QK8_0;

    for (int b = 0; b < j->B; b++) {
        int cur_pos = j->start_pos + b;
        int t_start = (is_swa && cur_pos >= swa_win) ? (cur_pos - swa_win + 1) : 0;
        int t_end   = cur_pos + 1;
        int n_att   = t_end - t_start;

        const float *qb = ctx->q + b * q_dim;
        const float *gb = ctx->gate + b * n_head;
        float       *ob = ctx->xb2 + b * q_dim;

        for (int hq = tid; hq < n_head; hq += n_threads) {
            const float *qh = qb + hq * hd;
            int hk = hq / kv_ratio;
            float *scores = ctx->attn_scores + hq * ctx->max_ctx;

            float max_s = -1e30f;
            if (ctx->kv_q8) {
                block_q8_0 qh_q8[LFM3_MAX_HEAD_DIM / QK8_0];
                lfm3_quantize_q8_0_kv(qh, qh_q8, hd);
                for (int t = t_start; t < t_end; t++) {
                    int slot = is_swa ? (t % kv_cap) : t;
                    const block_q8_0 *kh = k_cache_q8 + (size_t)slot * (size_t)kv_blks + hk * hd_blks;
                    float s = lfm3_vec_dot_q8_0_q8_0(hd, kh, qh_q8) * scale;
                    scores[t - t_start] = s;
                    if (s > max_s) max_s = s;
                }
            } else {
                for (int t = t_start; t < t_end; t++) {
                    int slot = is_swa ? (t % kv_cap) : t;
                    const ggml_fp16_t *kh = k_cache + (size_t)slot * (size_t)kv_dim + hk * hd;
                    float s = lfm3_vec_dot_f16_f32(hd, kh, qh) * scale;
                    scores[t - t_start] = s;
                    if (s > max_s) max_s = s;
                }
            }

            float sum_e = 0.0f;
            for (int k = 0; k < n_att; k++) {
                float e = expf(scores[k] - max_s);
                scores[k] = e;
                sum_e += e;
            }
            float gate_scale = has_gate ? (sigmoid_f32(gb[hq]) / sum_e) : (1.0f / sum_e);

            float *oh = ob + hq * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            if (ctx->kv_q8) {
                for (int t = t_start; t < t_end; t++) {
                    float w = scores[t - t_start] * gate_scale;
                    int slot = is_swa ? (t % kv_cap) : t;
                    const block_q8_0 *vh = v_cache_q8 + (size_t)slot * (size_t)kv_blks + hk * hd_blks;
                    lfm3_vec_axpy_q8_0(hd, w, vh, oh);
                }
            } else {
                for (int t = t_start; t < t_end; t++) {
                    float w = scores[t - t_start] * gate_scale;
                    int slot = is_swa ? (t % kv_cap) : t;
                    const ggml_fp16_t *vh = v_cache + (size_t)slot * (size_t)kv_dim + hk * hd;
                    for (int d = 0; d < hd; d++) {
                        oh[d] += w * lfm3_fp16_to_fp32(vh[d]);
                    }
                }
            }
        }
    }
}

/* ==================== Core Forward Chunk (B in 1..LFM3_MAX_BATCH) ==================== */

static float *lfm3_forward_chunk(lfm3_ctx_t *ctx, const lfm3_model_t *m,
                                 const int32_t *tokens, int B, bool compute_last_logits) {
    const lfm3_hparams_t *h = &m->h;
    const int n_embd   = h->n_embd;
    const int n_ff     = h->n_ff;
    const int n_head   = h->n_head;
    const int hd       = h->head_dim;
    const int d_conv   = h->l_cache - 1;
    const int start_pos = ctx->pos;

    if (start_pos + B > ctx->max_ctx) {
        fprintf(stderr, "[model] Context limit exceeded (%d + %d > %d)\n", start_pos, B, ctx->max_ctx);
        return NULL;
    }

    const lfm3_lora_t *lora = ctx->lora;
    const float lscale = lora ? lora->user_scale : 0.0f;

    const uint8_t *emb_base = (const uint8_t *)m->tok_embd.data;
    for (int b = 0; b < B; b++) {
        int32_t tok = tokens[b];
        if (tok < 0 || tok >= h->n_vocab) tok = 0;
        ctx->token_history[start_pos + b] = tok;
        lfm3_dequantize_row(m->tok_embd.type, emb_base + (size_t)tok * m->tok_embd.row_bytes,
                            ctx->x + b * n_embd, n_embd);
        if (lora && lora->tok_embd.a_data) {
            lfm3_lora_apply_embd(&lora->tok_embd, tok, ctx->x + b * n_embd, lscale);
        }
    }

    for (int il = 0; il < h->n_layer; il++) {
        const lfm3_layer_t *L = &m->layers[il];
        const lfm3_lora_layer_t *ll = lora ? &lora->layers[il] : NULL;

        for (int b = 0; b < B; b++) {
            rms_norm(ctx->xb + b * n_embd, ctx->x + b * n_embd, L->attn_norm, n_embd, h->rms_eps);
        }

        if (L->is_recr) {
            bool q8k = weight_uses_q8_K(L->sc_in_proj.type);
            bool q80 = (L->sc_in_proj.type == GGML_TYPE_Q4_0);
            quantize_activations(ctx, ctx->xb, n_embd, B, q8k, q80);
            run_matmul(ctx, &L->sc_in_proj, ctx->xb, ctx->bcx, B);
            if (ll && ll->sc_in_proj.a_data) {
                lfm3_lora_apply_pool(ctx->pool, &ll->sc_in_proj, ctx->xb, ctx->bcx, B, lscale);
            }

            float *state = ctx->conv_state[il];
            const float *cw = L->sc_conv;
            const int l_cache = h->l_cache;

            for (int b = 0; b < B; b++) {
                const float *B_vec = ctx->bcx + b * 3 * n_embd;
                const float *C_vec = B_vec + n_embd;
                const float *X_vec = C_vec + n_embd;
                float *y_out = ctx->xb2 + b * n_embd;

                if (d_conv == 6) {
                    /* Fast unrolled L_cache=7 specialization for LFM3 */
                    for (int d = 0; d < n_embd; d++) {
                        float bx = B_vec[d] * X_vec[d];
                        float *st = state + d * 6;
                        const float *w = cw + d * 7;
                        float acc = st[0] * w[0] + st[1] * w[1] + st[2] * w[2] +
                                    st[3] * w[3] + st[4] * w[4] + st[5] * w[5] + bx * w[6];
                        st[0] = st[1]; st[1] = st[2]; st[2] = st[3];
                        st[3] = st[4]; st[4] = st[5]; st[5] = bx;
                        y_out[d] = C_vec[d] * acc;
                    }
                } else {
                    for (int d = 0; d < n_embd; d++) {
                        float bx = B_vec[d] * X_vec[d];
                        const float *w = cw + d * l_cache;
                        float acc = bx * w[d_conv];
                        if (d_conv > 0) {
                            float *st = state + d * d_conv;
                            for (int k = 0; k < d_conv; k++) acc += st[k] * w[k];
                            for (int k = 0; k < d_conv - 1; k++) st[k] = st[k + 1];
                            st[d_conv - 1] = bx;
                        }
                        y_out[d] = C_vec[d] * acc;
                    }
                }
            }

            q8k = weight_uses_q8_K(L->sc_out_proj.type);
            q80 = (L->sc_out_proj.type == GGML_TYPE_Q4_0);
            quantize_activations(ctx, ctx->xb2, n_embd, B, q8k, q80);
            run_matmul(ctx, &L->sc_out_proj, ctx->xb2, ctx->xb, B);
            if (ll && ll->sc_out_proj.a_data) {
                lfm3_lora_apply_pool(ctx->pool, &ll->sc_out_proj, ctx->xb2, ctx->xb, B, lscale);
            }
        } else {
            int n_kv   = h->n_head_kv[il];
            int kv_dim = n_kv * hd;
            int q_dim  = n_head * hd;

            bool has_gate = (L->wgate.data != NULL);
            bool need_q8k = weight_uses_q8_K(L->wq.type) || weight_uses_q8_K(L->wk.type) ||
                            weight_uses_q8_K(L->wv.type) || (has_gate && weight_uses_q8_K(L->wgate.type));
            bool need_q80 = (L->wq.type == GGML_TYPE_Q4_0) || (L->wk.type == GGML_TYPE_Q4_0) ||
                            (L->wv.type == GGML_TYPE_Q4_0) || (has_gate && L->wgate.type == GGML_TYPE_Q4_0);
            quantize_activations(ctx, ctx->xb, n_embd, B, need_q8k, need_q80);

            qkvg_job_t qj = { &L->wq, &L->wk, &L->wv, has_gate ? &L->wgate : NULL, ctx->xb, ctx->act_q8_K, ctx->act_q8_0,
                              ctx->q, ctx->k, ctx->v, ctx->gate, B };
            lfm3_pool_run(ctx->pool, qkvg_worker, &qj);
            if (ll) {
                if (ll->wq.a_data) lfm3_lora_apply_pool(ctx->pool, &ll->wq, ctx->xb, ctx->q, B, lscale);
                if (ll->wk.a_data) lfm3_lora_apply_pool(ctx->pool, &ll->wk, ctx->xb, ctx->k, B, lscale);
                if (ll->wv.a_data) lfm3_lora_apply_pool(ctx->pool, &ll->wv, ctx->xb, ctx->v, B, lscale);
                if (has_gate && ll->wgate.a_data) lfm3_lora_apply_pool(ctx->pool, &ll->wgate, ctx->xb, ctx->gate, B, lscale);
            }

            const float *inv_freq = L->is_swa ? ctx->rope_inv_swa : ctx->rope_inv_full;
            int kv_cap = ctx->kv_cap[il];
            ggml_fp16_t *kc = ctx->k_cache[il];
            ggml_fp16_t *vc = ctx->v_cache[il];
            block_q8_0  *kc_q8 = ctx->k_cache_q8[il];
            block_q8_0  *vc_q8 = ctx->v_cache_q8[il];
            int kv_blks = kv_dim / QK8_0;

            for (int b = 0; b < B; b++) {
                int p = start_pos + b;
                float *qb = ctx->q + b * q_dim;
                float *kb = ctx->k + b * kv_dim;
                float *vb = ctx->v + b * kv_dim;

                if (L->bq) { for (int d = 0; d < q_dim;  d++) qb[d] += L->bq[d]; }
                if (L->bk) { for (int d = 0; d < kv_dim; d++) kb[d] += L->bk[d]; }
                if (L->bv) { for (int d = 0; d < kv_dim; d++) vb[d] += L->bv[d]; }

                for (int hq = 0; hq < n_head; hq++) {
                    float *qh = qb + hq * hd;
                    if (L->attn_q_norm) rms_norm(qh, qh, L->attn_q_norm, hd, h->rms_eps);
                    if (h->rope_neox) apply_rope_neox(qh, hd, p, inv_freq);
                    else              apply_rope_norm(qh, hd, p, inv_freq);
                }
                for (int hk = 0; hk < n_kv; hk++) {
                    float *kh = kb + hk * hd;
                    if (L->attn_k_norm) rms_norm(kh, kh, L->attn_k_norm, hd, h->rms_eps);
                    if (h->rope_neox) apply_rope_neox(kh, hd, p, inv_freq);
                    else              apply_rope_norm(kh, hd, p, inv_freq);
                }

                int slot = L->is_swa ? (p % kv_cap) : p;
                if (ctx->kv_q8) {
                    lfm3_quantize_q8_0_kv(kb, kc_q8 + (size_t)slot * (size_t)kv_blks, kv_dim);
                    lfm3_quantize_q8_0_kv(vb, vc_q8 + (size_t)slot * (size_t)kv_blks, kv_dim);
                } else {
                    ggml_fp16_t *k_dst = kc + (size_t)slot * (size_t)kv_dim;
                    ggml_fp16_t *v_dst = vc + (size_t)slot * (size_t)kv_dim;
                    for (int d = 0; d < kv_dim; d++) {
                        k_dst[d] = lfm3_fp32_to_fp16(kb[d]);
                        v_dst[d] = lfm3_fp32_to_fp16(vb[d]);
                    }
                }
            }

            attn_job_t aj = { ctx, m, il, start_pos, B };
            lfm3_pool_run(ctx->pool, attn_worker, &aj);

            bool wo_q8k = weight_uses_q8_K(L->wo.type);
            bool wo_q80 = (L->wo.type == GGML_TYPE_Q4_0);
            quantize_activations(ctx, ctx->xb2, q_dim, B, wo_q8k, wo_q80);
            run_matmul(ctx, &L->wo, ctx->xb2, ctx->xb, B);
            if (ll && ll->wo.a_data) {
                lfm3_lora_apply_pool(ctx->pool, &ll->wo, ctx->xb2, ctx->xb, B, lscale);
            }
        }

        /* Fused Sandwich Post-Attention RMSNorm + Residual Add */
        for (int b = 0; b < B; b++) {
            rms_norm_add(ctx->x + b * n_embd, ctx->xb + b * n_embd, L->post_attention_norm, n_embd, h->rms_eps);
        }

        int ffn_b_start = 0;
        int ffn_B = B;
        if (il == h->n_layer - 1 && B > 1) {
            if (!compute_last_logits) break;
            ffn_b_start = B - 1;
            ffn_B = 1;
        }

        for (int b = 0; b < ffn_B; b++) {
            rms_norm(ctx->xb + b * n_embd, ctx->x + (ffn_b_start + b) * n_embd, L->ffn_norm, n_embd, h->rms_eps);
        }

        bool fg_q8k = weight_uses_q8_K(L->ffn_gate.type) || weight_uses_q8_K(L->ffn_up.type);
        bool fg_q80 = (L->ffn_gate.type == GGML_TYPE_Q4_0) || (L->ffn_up.type == GGML_TYPE_Q4_0);
        quantize_activations(ctx, ctx->xb, n_embd, ffn_B, fg_q8k, fg_q80);

        float hg_buf[LFM3_MAX_BATCH * LFM3_LORA_MAX_RANK];
        float hu_buf[LFM3_MAX_BATCH * LFM3_LORA_MAX_RANK];
        const lfm3_lora_pair_t *lg = (ll && ll->ffn_gate.a_data && lscale != 0.0f) ? &ll->ffn_gate : NULL;
        const lfm3_lora_pair_t *lu = (ll && ll->ffn_up.a_data   && lscale != 0.0f) ? &ll->ffn_up   : NULL;
        if (lg) {
            for (int b = 0; b < ffn_B; b++) {
                lfm3_lora_project_a(lg, ctx->xb + b * n_embd, hg_buf + (size_t)b * (size_t)lg->rank);
            }
        }
        if (lu) {
            for (int b = 0; b < ffn_B; b++) {
                lfm3_lora_project_a(lu, ctx->xb + b * n_embd, hu_buf + (size_t)b * (size_t)lu->rank);
            }
        }
        ffn_fused_job_t fj = {
            &L->ffn_gate, &L->ffn_up, ctx->xb, ctx->act_q8_K, ctx->act_q8_0, ctx->hb, ffn_B,
            lg, lu, lg ? hg_buf : NULL, lu ? hu_buf : NULL,
            lg ? (lscale * lg->alpha_scale) : 0.0f,
            lu ? (lscale * lu->alpha_scale) : 0.0f
        };
        lfm3_pool_run(ctx->pool, ffn_fused_worker, &fj);

        bool fd_q8k = weight_uses_q8_K(L->ffn_down.type);
        bool fd_q80 = (L->ffn_down.type == GGML_TYPE_Q4_0);
        quantize_activations(ctx, ctx->hb, n_ff, ffn_B, fd_q8k, fd_q80);
        run_matmul(ctx, &L->ffn_down, ctx->hb, ctx->xb, ffn_B);
        if (ll && ll->ffn_down.a_data) {
            lfm3_lora_apply_pool(ctx->pool, &ll->ffn_down, ctx->hb, ctx->xb, ffn_B, lscale);
        }

        /* Fused Sandwich Post-FFN RMSNorm + Residual Add */
        for (int b = 0; b < ffn_B; b++) {
            rms_norm_add(ctx->x + (ffn_b_start + b) * n_embd, ctx->xb + b * n_embd, L->post_ffw_norm, n_embd, h->rms_eps);
        }
    }

    ctx->pos = start_pos + B;
    ctx->token_history_len = ctx->pos;

    if (!compute_last_logits) return NULL;

    float *last_x = ctx->x + (B - 1) * n_embd;
    rms_norm(ctx->xb, last_x, m->output_norm, n_embd, h->rms_eps);
    bool out_q8k = weight_uses_q8_K(m->output_weight.type);
    bool out_q80 = (m->output_weight.type == GGML_TYPE_Q4_0);
    quantize_activations(ctx, ctx->xb, n_embd, 1, out_q8k, out_q80);
    run_matmul(ctx, &m->output_weight, ctx->xb, ctx->logits, 1);
    if (lora && lora->output_weight.a_data) {
        lfm3_lora_apply_pool(ctx->pool, &lora->output_weight, ctx->xb, ctx->logits, 1, lscale);
    }

    return ctx->logits;
}

float *lfm3_forward_token(lfm3_ctx_t *ctx, const lfm3_model_t *m, int32_t token, bool compute_logits) {
    return lfm3_forward_chunk(ctx, m, &token, 1, compute_logits);
}

float *lfm3_forward_batch(lfm3_ctx_t *ctx, const lfm3_model_t *m,
                          const int32_t *tokens, int n_tokens, bool compute_last_logits) {
    if (n_tokens <= 0) return NULL;
    if (ctx->pos + n_tokens > ctx->max_ctx) {
        fprintf(stderr, "[model] Context limit exceeded (%d + %d > %d)\n", ctx->pos, n_tokens, ctx->max_ctx);
        return NULL;
    }
    int offset = 0;
    float *logits = NULL;
    while (offset < n_tokens) {
        int chunk = n_tokens - offset;
        if (chunk > LFM3_MAX_BATCH) chunk = LFM3_MAX_BATCH;
        bool is_last = (offset + chunk == n_tokens);
        logits = lfm3_forward_chunk(ctx, m, tokens + offset, chunk, is_last && compute_last_logits);
        if (is_last && compute_last_logits && !logits) return NULL;
        offset += chunk;
    }
    return logits;
}
