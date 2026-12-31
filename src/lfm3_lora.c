#include "lfm3_lora.h"
#include "lfm3_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline bool is_lora_tensor_type(ggml_type_t t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

static float dot_lora_row(ggml_type_t t, const void *row, const float *vec, int n) {
    switch (t) {
        case GGML_TYPE_F32:
            return lfm3_vec_dot_f32(n, (const float *)row, vec);
        case GGML_TYPE_F16:
            return lfm3_vec_dot_f16_f32(n, (const ggml_fp16_t *)row, vec);
        case GGML_TYPE_BF16: {
            const uint16_t *p = (const uint16_t *)row;
            float sum = 0.0f;
            for (int i = 0; i < n; i++) sum += bf16_to_f32(p[i]) * vec[i];
            return sum;
        }
        default:
            return 0.0f;
    }
}

/* Match <base_name>.lora_a [ne0=in_dim, ne1=rank] & <base_name>.lora_b [ne0=rank, ne1=out_dim] */
static int bind_linear_pair(const gguf_file_t *g, const char *base_name,
                            int exp_in, int exp_out, float global_alpha, bool has_global_alpha,
                            lfm3_lora_pair_t *out, int *matched, int *max_rank) {
    char na[160], nb[160];
    snprintf(na, sizeof(na), "%s.lora_a", base_name);
    snprintf(nb, sizeof(nb), "%s.lora_b", base_name);

    const gguf_tensor_t *ta = gguf_find_tensor(g, na);
    const gguf_tensor_t *tb = gguf_find_tensor(g, nb);
    if (!ta && !tb) return 0; /* Optional: adapter does not target this weight */
    if (!ta || !tb) {
        fprintf(stderr, "[lora] Incomplete pair for '%s' (missing lora_a or lora_b)\n", base_name);
        return -1;
    }
    if (!is_lora_tensor_type(ta->type) || !is_lora_tensor_type(tb->type)) {
        fprintf(stderr, "[lora] Unsupported tensor type for '%s' (%s / %s; expected F32/F16/BF16)\n",
                base_name, ggml_type_name(ta->type), ggml_type_name(tb->type));
        return -1;
    }
    if (ta->n_dims != 2 || tb->n_dims != 2) {
        fprintf(stderr, "[lora] Expected 2D tensors for '%s'\n", base_name);
        return -1;
    }
    if ((int)ta->dims[0] != exp_in || (int)tb->dims[1] != exp_out) {
        fprintf(stderr, "[lora] Shape mismatch for '%s': lora_a=(%llu,%llu) lora_b=(%llu,%llu), expected in=%d out=%d\n",
                base_name,
                (unsigned long long)ta->dims[0], (unsigned long long)ta->dims[1],
                (unsigned long long)tb->dims[0], (unsigned long long)tb->dims[1],
                exp_in, exp_out);
        return -1;
    }
    if (ta->dims[1] != tb->dims[0] || ta->dims[1] == 0 || ta->dims[1] > LFM3_LORA_MAX_RANK) {
        fprintf(stderr, "[lora] Invalid rank for '%s': a.ne1=%llu b.ne0=%llu (max=%d)\n",
                base_name, (unsigned long long)ta->dims[1], (unsigned long long)tb->dims[0], LFM3_LORA_MAX_RANK);
        return -1;
    }

    int rank = (int)ta->dims[1];
    float alpha = has_global_alpha ? global_alpha : (float)rank;

    /* Optional per-tensor alpha override if present */
    char alpha_key[180];
    snprintf(alpha_key, sizeof(alpha_key), "%s.lora_a.alpha", base_name);
    float local_alpha = 0.0f;
    if (gguf_get_f32(g, alpha_key, &local_alpha)) alpha = local_alpha;

    out->a_data      = ta->data;
    out->b_data      = tb->data;
    out->a_type      = ta->type;
    out->b_type      = tb->type;
    out->in_dim      = exp_in;
    out->out_dim     = exp_out;
    out->rank        = rank;
    out->a_row_bytes = ggml_type_row_bytes(ta->type, (size_t)ta->dims[0]);
    out->b_row_bytes = ggml_type_row_bytes(tb->type, (size_t)tb->dims[0]);
    out->alpha_scale = alpha / (float)rank;

    (*matched)++;
    if (rank > *max_rank) *max_rank = rank;
    return 0;
}

/* token_embd.weight LoRA follows llama.cpp convention:
 * lora_a: [ne0 = rank, ne1 = n_vocab]  (row tok_id has length rank)
 * lora_b: [ne0 = rank, ne1 = n_embd]   (row d has length rank) */
static int bind_embd_pair(const gguf_file_t *g, int n_embd, int n_vocab,
                          float global_alpha, bool has_global_alpha,
                          lfm3_lora_pair_t *out, int *matched, int *max_rank) {
    const gguf_tensor_t *ta = gguf_find_tensor(g, "token_embd.weight.lora_a");
    const gguf_tensor_t *tb = gguf_find_tensor(g, "token_embd.weight.lora_b");
    if (!ta && !tb) return 0;
    if (!ta || !tb) {
        fprintf(stderr, "[lora] Incomplete token_embd.weight LoRA pair\n");
        return -1;
    }
    if (!is_lora_tensor_type(ta->type) || !is_lora_tensor_type(tb->type) ||
        ta->n_dims != 2 || tb->n_dims != 2) {
        fprintf(stderr, "[lora] Invalid token_embd.weight LoRA tensor type/rank\n");
        return -1;
    }
    if ((int)ta->dims[1] != n_vocab || (int)tb->dims[1] != n_embd ||
        ta->dims[0] != tb->dims[0] || ta->dims[0] == 0 || ta->dims[0] > LFM3_LORA_MAX_RANK) {
        fprintf(stderr, "[lora] Shape mismatch for token_embd.weight LoRA\n");
        return -1;
    }
    int rank = (int)ta->dims[0];
    float alpha = has_global_alpha ? global_alpha : (float)rank;

    out->a_data      = ta->data;
    out->b_data      = tb->data;
    out->a_type      = ta->type;
    out->b_type      = tb->type;
    out->in_dim      = n_vocab;
    out->out_dim     = n_embd;
    out->rank        = rank;
    out->a_row_bytes = ggml_type_row_bytes(ta->type, (size_t)rank);
    out->b_row_bytes = ggml_type_row_bytes(tb->type, (size_t)rank);
    out->alpha_scale = alpha / (float)rank;

    (*matched)++;
    if (rank > *max_rank) *max_rank = rank;
    return 0;
}

int lfm3_lora_load(lfm3_lora_t *lora, const char *path, const lfm3_model_t *m, float user_scale) {
    if (!lora || !path || !m) return -1;
    lfm3_quant_init();
    memset(lora, 0, sizeof(*lora));
    lora->gguf.fd    = -1;
    lora->user_scale = user_scale;

    if (gguf_open(&lora->gguf, path) != 0) {
        return -1;
    }

    /* Validate optional adapter metadata if present */
    gguf_str_t str_v;
    if (gguf_get_str(&lora->gguf, "general.type", &str_v)) {
        if (str_v.len != 7 || memcmp(str_v.data, "adapter", 7) != 0) {
            fprintf(stderr, "[lora] Expected general.type='adapter', got '%.*s'\n",
                    (int)str_v.len, str_v.data);
            lfm3_lora_free(lora);
            return -1;
        }
    }
    if (gguf_get_str(&lora->gguf, "adapter.type", &str_v)) {
        if (str_v.len != 4 || memcmp(str_v.data, "lora", 4) != 0) {
            fprintf(stderr, "[lora] Unsupported adapter.type='%.*s' (only 'lora' supported)\n",
                    (int)str_v.len, str_v.data);
            lfm3_lora_free(lora);
            return -1;
        }
    }
    if (gguf_get_str(&lora->gguf, "general.architecture", &str_v)) {
        const char *m_arch = lfm3_arch_short(m->h.arch);
        if (str_v.len != strlen(m_arch) || memcmp(str_v.data, m_arch, str_v.len) != 0) {
            fprintf(stderr, "[lora] Architecture mismatch: adapter='%.*s', base='%s'\n",
                    (int)str_v.len, str_v.data, m_arch);
            lfm3_lora_free(lora);
            return -1;
        }
    }

    float alpha = 0.0f;
    bool has_alpha = gguf_get_f32(&lora->gguf, "adapter.lora.alpha", &alpha);
    lora->alpha = alpha;

    const lfm3_hparams_t *h = &m->h;
    int matched = 0, max_rank = 0;

    if (bind_embd_pair(&lora->gguf, h->n_embd, h->n_vocab, alpha, has_alpha,
                       &lora->tok_embd, &matched, &max_rank) != 0) {
        lfm3_lora_free(lora);
        return -1;
    }
    if (bind_linear_pair(&lora->gguf, "output.weight", h->n_embd, h->n_vocab,
                         alpha, has_alpha, &lora->output_weight, &matched, &max_rank) != 0) {
        lfm3_lora_free(lora);
        return -1;
    }

    int q_dim = h->n_head * h->head_dim;
    char tname[128];
    for (int i = 0; i < h->n_layer; i++) {
        lfm3_lora_layer_t *ll = &lora->layers[i];
        const lfm3_layer_t *bl = &m->layers[i];

        snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", i);
        if (bind_linear_pair(&lora->gguf, tname, h->n_embd, h->n_ff, alpha, has_alpha, &ll->ffn_gate, &matched, &max_rank) != 0) goto fail;
        snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", i);
        if (bind_linear_pair(&lora->gguf, tname, h->n_embd, h->n_ff, alpha, has_alpha, &ll->ffn_up, &matched, &max_rank) != 0) goto fail;
        snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", i);
        if (bind_linear_pair(&lora->gguf, tname, h->n_ff, h->n_embd, alpha, has_alpha, &ll->ffn_down, &matched, &max_rank) != 0) goto fail;

        if (bl->is_recr) {
            snprintf(tname, sizeof(tname), "blk.%d.shortconv.in_proj.weight", i);
            if (bind_linear_pair(&lora->gguf, tname, h->n_embd, 3 * h->n_embd, alpha, has_alpha, &ll->sc_in_proj, &matched, &max_rank) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.shortconv.out_proj.weight", i);
            if (bind_linear_pair(&lora->gguf, tname, h->n_embd, h->n_embd, alpha, has_alpha, &ll->sc_out_proj, &matched, &max_rank) != 0) goto fail;
        } else {
            int kv_dim = h->n_head_kv[i] * h->head_dim;
            snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", i);
            if (bind_linear_pair(&lora->gguf, tname, h->n_embd, q_dim, alpha, has_alpha, &ll->wq, &matched, &max_rank) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", i);
            if (bind_linear_pair(&lora->gguf, tname, h->n_embd, kv_dim, alpha, has_alpha, &ll->wk, &matched, &max_rank) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", i);
            if (bind_linear_pair(&lora->gguf, tname, h->n_embd, kv_dim, alpha, has_alpha, &ll->wv, &matched, &max_rank) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", i);
            if (bind_linear_pair(&lora->gguf, tname, q_dim, h->n_embd, alpha, has_alpha, &ll->wo, &matched, &max_rank) != 0) goto fail;
            if (bl->wgate.data) {
                snprintf(tname, sizeof(tname), "blk.%d.attn_gate.weight", i);
                if (bind_linear_pair(&lora->gguf, tname, h->n_embd, h->n_head, alpha, has_alpha, &ll->wgate, &matched, &max_rank) != 0) goto fail;
            }
        }
    }

    if (matched == 0) {
        fprintf(stderr, "[lora] No matching LoRA tensor pairs found in '%s' for %s base model\n",
                path, lfm3_arch_short(h->arch));
        lfm3_lora_free(lora);
        return -1;
    }

    lora->n_tensors_matched = matched;
    lora->max_rank          = max_rank;
    return 0;

fail:
    lfm3_lora_free(lora);
    return -1;
}

void lfm3_lora_free(lfm3_lora_t *lora) {
    if (!lora) return;
    gguf_close(&lora->gguf);
    memset(lora, 0, sizeof(*lora));
    lora->gguf.fd = -1;
}

void lfm3_lora_project_a(const lfm3_lora_pair_t *p, const float *x, float *h_out) {
    if (!p || !p->a_data) return;
    const uint8_t *ab = (const uint8_t *)p->a_data;
    for (int r = 0; r < p->rank; r++) {
        h_out[r] = dot_lora_row(p->a_type, ab + (size_t)r * p->a_row_bytes, x, p->in_dim);
    }
}

float lfm3_lora_dot_b_row(const lfm3_lora_pair_t *p, int row, const float *h, float eff_scale) {
    const uint8_t *bb = (const uint8_t *)p->b_data;
    return eff_scale * dot_lora_row(p->b_type, bb + (size_t)row * p->b_row_bytes, h, p->rank);
}

typedef struct {
    const lfm3_lora_pair_t *p;
    const float            *act;
    float                  *h_mat; /* [B * rank] */
    float                  *out;   /* [B * out_dim] */
    int                     B;
    float                   eff;
} lora_pool_job_t;

static void lora_proj_a_worker(int tid, int n_threads, void *arg) {
    const lora_pool_job_t *j = (const lora_pool_job_t *)arg;
    const lfm3_lora_pair_t *p = j->p;
    int total = j->B * p->rank;
    int chunk = (total + n_threads - 1) / n_threads;
    int s0 = tid * chunk;
    int s1 = s0 + chunk;
    if (s0 >= total) return;
    if (s1 > total) s1 = total;

    const uint8_t *ab = (const uint8_t *)p->a_data;
    for (int idx = s0; idx < s1; idx++) {
        int b = idx / p->rank;
        int r = idx % p->rank;
        const float *xb = j->act + (size_t)b * (size_t)p->in_dim;
        j->h_mat[idx] = dot_lora_row(p->a_type, ab + (size_t)r * p->a_row_bytes, xb, p->in_dim);
    }
}

static void lora_proj_b_worker(int tid, int n_threads, void *arg) {
    const lora_pool_job_t *j = (const lora_pool_job_t *)arg;
    const lfm3_lora_pair_t *p = j->p;
    int out_dim = p->out_dim;
    int chunk = (out_dim + n_threads - 1) / n_threads;
    int o0 = tid * chunk;
    int o1 = o0 + chunk;
    if (o0 >= out_dim) return;
    if (o1 > out_dim) o1 = out_dim;

    const uint8_t *bb = (const uint8_t *)p->b_data;
    const int rank = p->rank;
    const int B    = j->B;
    const float eff = j->eff;

    for (int o = o0; o < o1; o++) {
        const void *brow = bb + (size_t)o * p->b_row_bytes;
        for (int b = 0; b < B; b++) {
            const float *hb = j->h_mat + (size_t)b * (size_t)rank;
            j->out[(size_t)b * (size_t)out_dim + (size_t)o] += eff * dot_lora_row(p->b_type, brow, hb, rank);
        }
    }
}

void lfm3_lora_apply(const lfm3_lora_pair_t *p, const float *act, float *out, int B, float user_scale) {
    lfm3_lora_apply_pool(NULL, p, act, out, B, user_scale);
}

void lfm3_lora_apply_pool(lfm3_pool_t *pool, const lfm3_lora_pair_t *p,
                          const float *act, float *out, int B, float user_scale) {
    if (!p || !p->a_data || !p->b_data || B <= 0) return;
    float eff = user_scale * p->alpha_scale;
    if (eff == 0.0f) return;

    int nt = pool ? lfm3_pool_num_threads(pool) : 1;
    if (nt <= 1 || ((size_t)B * (size_t)p->out_dim < 512 && (size_t)B * (size_t)p->in_dim * (size_t)p->rank < 16384)) {
        float h[LFM3_LORA_MAX_RANK];
        const uint8_t *bb = (const uint8_t *)p->b_data;
        for (int b = 0; b < B; b++) {
            const float *xb = act + (size_t)b * (size_t)p->in_dim;
            float       *yb = out + (size_t)b * (size_t)p->out_dim;
            lfm3_lora_project_a(p, xb, h);
            for (int o = 0; o < p->out_dim; o++) {
                yb[o] += eff * dot_lora_row(p->b_type, bb + (size_t)o * p->b_row_bytes, h, p->rank);
            }
        }
        return;
    }

    /* Stack scratch for B <= LFM3_MAX_BATCH (8 * 512 * 4 = 16 KB max), heap fallback otherwise */
    float h_stack[LFM3_MAX_BATCH * LFM3_LORA_MAX_RANK];
    float *h_mat = h_stack;
    bool heap_h = false;
    if (B > LFM3_MAX_BATCH) {
        h_mat = (float *)malloc((size_t)B * (size_t)p->rank * sizeof(float));
        if (!h_mat) return;
        heap_h = true;
    }

    lora_pool_job_t job = { p, act, h_mat, out, B, eff };
    if ((size_t)B * (size_t)p->rank >= 4 && (size_t)p->in_dim >= 256) {
        lfm3_pool_run(pool, lora_proj_a_worker, &job);
    } else {
        for (int b = 0; b < B; b++) {
            lfm3_lora_project_a(p, act + (size_t)b * (size_t)p->in_dim, h_mat + (size_t)b * (size_t)p->rank);
        }
    }
    lfm3_pool_run(pool, lora_proj_b_worker, &job);

    if (heap_h) free(h_mat);
}

void lfm3_lora_apply_embd(const lfm3_lora_pair_t *p, int32_t token_id, float *out, float user_scale) {
    if (!p || !p->a_data || !p->b_data) return;
    if (token_id < 0 || token_id >= p->in_dim) return;
    float eff = user_scale * p->alpha_scale;
    if (eff == 0.0f) return;

    float h[LFM3_LORA_MAX_RANK];
    const uint8_t *arow = (const uint8_t *)p->a_data + (size_t)token_id * p->a_row_bytes;
    switch (p->a_type) {
        case GGML_TYPE_F32:
            memcpy(h, arow, (size_t)p->rank * sizeof(float));
            break;
        case GGML_TYPE_F16: {
            const ggml_fp16_t *fp = (const ggml_fp16_t *)arow;
            for (int r = 0; r < p->rank; r++) h[r] = lfm3_fp16_to_fp32(fp[r]);
            break;
        }
        case GGML_TYPE_BF16: {
            const uint16_t *bp = (const uint16_t *)arow;
            for (int r = 0; r < p->rank; r++) h[r] = bf16_to_f32(bp[r]);
            break;
        }
        default:
            return;
    }

    const uint8_t *bb = (const uint8_t *)p->b_data;
    for (int o = 0; o < p->out_dim; o++) {
        out[o] += eff * dot_lora_row(p->b_type, bb + (size_t)o * p->b_row_bytes, h, p->rank);
    }
}
