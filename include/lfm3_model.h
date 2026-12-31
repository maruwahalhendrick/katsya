#ifndef LFM3_MODEL_H
#define LFM3_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "lfm3_gguf.h"
#include "lfm3_quant.h"
#include "lfm3_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LFM3_MAX_LAYERS   64
#define LFM3_MAX_BATCH    8
#define LFM3_MAX_HEAD_DIM 256
#define LFM3_MAX_CKPTS    3

typedef struct {
    const void *data;
    ggml_type_t type;
    int         ne0; /* columns (input dim) */
    int         ne1; /* rows (output dim) */
    size_t      row_bytes;
} lfm3_weight_t;

typedef struct {
    bool is_recr; /* true = ShortConv, false = Attention */
    bool is_swa;  /* true = Sliding Window Attention (256), false = Full Attention */

    const float *attn_norm;           /* [n_embd] */
    const float *post_attention_norm; /* [n_embd] or NULL */
    const float *ffn_norm;            /* [n_embd] */
    const float *post_ffw_norm;       /* [n_embd] or NULL */

    /* ShortConv weights (when is_recr == true) */
    const float  *sc_conv;            /* [l_cache, n_embd] F32 */
    lfm3_weight_t sc_in_proj;         /* [n_embd -> 3*n_embd] */
    lfm3_weight_t sc_out_proj;        /* [n_embd -> n_embd] */

    /* Attention weights (when is_recr == false) */
    const float  *attn_q_norm;        /* [head_dim] F32 or NULL */
    const float  *attn_k_norm;        /* [head_dim] F32 or NULL */
    const float  *bq;                 /* [n_head * head_dim] F32 or NULL (Qwen2) */
    const float  *bk;                 /* [n_head_kv * head_dim] F32 or NULL (Qwen2) */
    const float  *bv;                 /* [n_head_kv * head_dim] F32 or NULL (Qwen2) */
    lfm3_weight_t wq;                 /* [n_embd -> n_head * head_dim] */
    lfm3_weight_t wk;                 /* [n_embd -> n_head_kv * head_dim] */
    lfm3_weight_t wv;                 /* [n_embd -> n_head_kv * head_dim] */
    lfm3_weight_t wo;                 /* [n_head * head_dim -> n_embd] */
    lfm3_weight_t wgate;              /* [n_embd -> n_head] */

    /* Dense SwiGLU FFN weights (every layer) */
    lfm3_weight_t ffn_gate;           /* [n_embd -> n_ff] */
    lfm3_weight_t ffn_up;             /* [n_embd -> n_ff] */
    lfm3_weight_t ffn_down;           /* [n_ff -> n_embd] */
} lfm3_layer_t;

typedef enum {
    LFM3_ARCH_LFM3  = 0,
    LFM3_ARCH_QWEN3 = 1,
    LFM3_ARCH_QWEN2 = 2,
    LFM3_ARCH_LLAMA = 3,
} lfm3_arch_t;

typedef struct {
    lfm3_arch_t arch;
    bool  rope_neox; /* true: split-half NeoX (LFM3/Qwen2/Qwen3), false: paired norm (Llama) */
    int   n_layer;
    int   n_vocab;
    int   n_embd;
    int   n_ff;
    int   n_head;
    int   head_dim;
    int   n_head_kv_default;
    int   n_head_kv[LFM3_MAX_LAYERS];
    bool  is_recr[LFM3_MAX_LAYERS];
    bool  is_swa[LFM3_MAX_LAYERS];
    int   sliding_window;
    int   l_cache;
    int   rope_dim;
    float rms_eps;
    float rope_freq_base;
    float rope_freq_base_swa;
    int   max_ctx_train;
} lfm3_hparams_t;

typedef struct {
    lfm3_hparams_t h;
    lfm3_weight_t  tok_embd;
    lfm3_weight_t  output_weight; /* Tied to tok_embd if absent */
    const float   *output_norm;
    const float   *rope_freqs;    /* [head_dim/2] F32 for full attn layers, or NULL */
    lfm3_layer_t   layers[LFM3_MAX_LAYERS];
} lfm3_model_t;

typedef struct lfm3_lora lfm3_lora_t;

typedef struct {
    bool         valid;
    int          pos;
    int32_t     *tokens;
    float       *conv_state[LFM3_MAX_LAYERS];
    ggml_fp16_t *swa_k[LFM3_MAX_LAYERS];
    ggml_fp16_t *swa_v[LFM3_MAX_LAYERS];
    block_q8_0  *swa_k_q8[LFM3_MAX_LAYERS];
    block_q8_0  *swa_v_q8[LFM3_MAX_LAYERS];
} lfm3_ckpt_t;

typedef struct {
    int            max_ctx;
    int            pos; /* Current sequence position (number of tokens processed) */
    int            n_threads;
    lfm3_pool_t   *pool;
    const lfm3_lora_t *lora; /* Optional runtime LoRA adapter (hot-swappable, NULL = base model) */

    /* Per-layer caches */
    /* ShortConv state: [l_cache-1][n_embd] per conv layer (stored per channel [n_embd][d_conv]) */
    float         *conv_state[LFM3_MAX_LAYERS];
    /* Attention KV cache: FP16 (default for LFM3) or Q8_0 (--kv-q8, ~47% less RAM for dense Qwen3!) */
    bool           kv_q8;
    ggml_fp16_t   *k_cache[LFM3_MAX_LAYERS];
    ggml_fp16_t   *v_cache[LFM3_MAX_LAYERS];
    block_q8_0    *k_cache_q8[LFM3_MAX_LAYERS];
    block_q8_0    *v_cache_q8[LFM3_MAX_LAYERS];
    int            kv_cap[LFM3_MAX_LAYERS];

    /* Lightweight prefix checkpoints (ShortConv + SWA snapshots for LFM3; Dense GQA rolls back in O(1)) */
    lfm3_ckpt_t    ckpts[LFM3_MAX_CKPTS];

    /* Precomputed RoPE inv_freq tables [head_dim/2] */
    float         *rope_inv_full;
    float         *rope_inv_swa;

    /* Reusable scratchpads (zero malloc during inference!) */
    float         *x;           /* [LFM3_MAX_BATCH * n_embd] */
    float         *xb;          /* [LFM3_MAX_BATCH * n_embd] */
    float         *xb2;         /* [LFM3_MAX_BATCH * n_embd] */
    float         *bcx;         /* [LFM3_MAX_BATCH * 3 * n_embd] */
    float         *q;           /* [LFM3_MAX_BATCH * n_head * head_dim] */
    float         *k;           /* [LFM3_MAX_BATCH * n_kv_dim] */
    float         *v;           /* [LFM3_MAX_BATCH * n_kv_dim] */
    float         *gate;        /* [LFM3_MAX_BATCH * n_head] */
    float         *attn_scores; /* [n_head * max_ctx] */
    float         *hb;          /* [LFM3_MAX_BATCH * n_ff] */
    float         *logits;      /* [n_vocab] */

    /* Quantized activation scratchpads for fast integer SIMD matmul */
    block_q8_K      *act_q8_K;    /* [LFM3_MAX_BATCH * (max(n_embd, n_ff) / 256)] */
    block_q8_0_fast *act_q8_0;    /* [LFM3_MAX_BATCH * (max(n_embd, n_ff) / 32)] */

    /* Track processed token history for prefix KV cache reuse */
    int32_t       *token_history;
    int            token_history_len;

    size_t         state_bytes; /* Total heap bytes allocated by context */
} lfm3_ctx_t;

int  lfm3_model_load(lfm3_model_t *m, const gguf_file_t *g);
int  lfm3_ctx_init(lfm3_ctx_t *ctx, const lfm3_model_t *m, int max_ctx, int n_threads, bool kv_q8);
void lfm3_ctx_free(lfm3_ctx_t *ctx);
void lfm3_ctx_reset(lfm3_ctx_t *ctx, const lfm3_model_t *m);
void lfm3_ctx_set_lora(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_lora_t *lora);

/* Model-aware ChatML / Llama-3 formatting helpers */
const char *lfm3_arch_name(lfm3_arch_t arch);
const char *lfm3_arch_short(lfm3_arch_t arch);
const char *lfm3_chat_bos(const lfm3_model_t *m, bool llama3_fmt);
const char *lfm3_chat_think_prefix(const lfm3_model_t *m, bool enable_thinking);

/* Forward single token at ctx->pos, advances ctx->pos by 1.
 * If compute_logits is true, populates ctx->logits[0..n_vocab-1] and returns ctx->logits. */
float *lfm3_forward_token(lfm3_ctx_t *ctx, const lfm3_model_t *m, int32_t token, bool compute_logits);

/* Batched forward for prompt prefill (up to arbitrary n_tokens, chunked into LFM3_MAX_BATCH).
 * Computes logits ONLY for the final token if compute_last_logits == true. */
float *lfm3_forward_batch(lfm3_ctx_t *ctx, const lfm3_model_t *m,
                          const int32_t *tokens, int n_tokens, bool compute_last_logits);

/* Save a reusable prefix checkpoint in slot [0..LFM3_MAX_CKPTS-1] (e.g. slot 0 = system+tools).
 * For LFM3 Tri-Hybrid, snapshots only mutable ShortConv + SWA ring buffers (~3.1 MB) while
 * immutable FullAttn KV slots stay in place. Returns 0 on success, -1 on error. */
int  lfm3_ctx_save_checkpoint(lfm3_ctx_t *ctx, const lfm3_model_t *m, int slot);
void lfm3_ctx_clear_checkpoints(lfm3_ctx_t *ctx);

/* Check if current ctx state or any saved checkpoint matches a prefix of tokens.
 * - For Dense GQA (Qwen3/Qwen2.5/Llama): rolls back in O(1) to the exact Longest Common Prefix.
 * - For Hybrid (LFM3): keeps exact prefix if matched, else restores deepest valid checkpoint <= LCP.
 * Always leaves at least 1 uncached token so fresh logits are computed. Returns skip count. */
int lfm3_ctx_prepare_prefix(lfm3_ctx_t *ctx, const lfm3_model_t *m,
                            const int32_t *tokens, int n_tokens);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_MODEL_H */
