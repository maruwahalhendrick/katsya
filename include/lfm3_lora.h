#ifndef LFM3_LORA_H
#define LFM3_LORA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "lfm3_gguf.h"
#include "lfm3_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LFM3_LORA_MAX_RANK 512

typedef struct {
    const void *a_data;      /* [ne0 = in_dim, ne1 = rank] (or [rank, vocab] for tok_embd) */
    const void *b_data;      /* [ne0 = rank, ne1 = out_dim] (or [rank, embd] for tok_embd) */
    ggml_type_t a_type;      /* F32, F16, or BF16 */
    ggml_type_t b_type;      /* F32, F16, or BF16 */
    int         in_dim;
    int         out_dim;
    int         rank;
    size_t      a_row_bytes;
    size_t      b_row_bytes;
    float       alpha_scale; /* alpha / (float)rank */
} lfm3_lora_pair_t;

typedef struct {
    lfm3_lora_pair_t sc_in_proj;
    lfm3_lora_pair_t sc_out_proj;
    lfm3_lora_pair_t wq;
    lfm3_lora_pair_t wk;
    lfm3_lora_pair_t wv;
    lfm3_lora_pair_t wo;
    lfm3_lora_pair_t wgate;
    lfm3_lora_pair_t ffn_gate;
    lfm3_lora_pair_t ffn_up;
    lfm3_lora_pair_t ffn_down;
} lfm3_lora_layer_t;

typedef struct lfm3_lora {
    gguf_file_t       gguf;
    float             alpha;
    float             user_scale;
    int               n_tensors_matched;
    int               max_rank;
    lfm3_lora_pair_t  tok_embd;
    lfm3_lora_pair_t  output_weight;
    lfm3_lora_layer_t layers[LFM3_MAX_LAYERS];
} lfm3_lora_t;

/* Load a standard llama.cpp-compatible GGUF LoRA adapter (mmap zero-copy) and validate
 * all tensor shapes against the target base model `m`. Returns 0 on success, -1 on error. */
int  lfm3_lora_load(lfm3_lora_t *lora, const char *path, const lfm3_model_t *m, float user_scale);
void lfm3_lora_free(lfm3_lora_t *lora);

/* Compute h[0..rank-1] = A * x for a single activation vector x[0..in_dim-1]. */
void lfm3_lora_project_a(const lfm3_lora_pair_t *p, const float *x, float *h_out);

/* Compute single output row contribution: scale * dot(B_row[row], h). */
float lfm3_lora_dot_b_row(const lfm3_lora_pair_t *p, int row, const float *h, float eff_scale);

/* Apply out[b, :] += (user_scale * alpha_scale) * B * (A * act[b, :]) for b = 0..B-1.
 * lfm3_lora_apply_pool parallelizes both A*x and B*H across worker threads when beneficial. */
void lfm3_lora_apply(const lfm3_lora_pair_t *p, const float *act, float *out, int B, float user_scale);
void lfm3_lora_apply_pool(lfm3_pool_t *pool, const lfm3_lora_pair_t *p,
                          const float *act, float *out, int B, float user_scale);

/* Apply token-embedding LoRA delta for a single token id: out[0..embd-1] += eff_scale * B * A[tok]. */
void lfm3_lora_apply_embd(const lfm3_lora_pair_t *p, int32_t token_id, float *out, float user_scale);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_LORA_H */
