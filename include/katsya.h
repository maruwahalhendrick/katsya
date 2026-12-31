#ifndef KATSYA_H
#define KATSYA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KATSYA_ABI_VERSION    1
#define KATSYA_VERSION_MAJOR  4
#define KATSYA_VERSION_MINOR  5
#define KATSYA_VERSION_PATCH  1
#define KATSYA_VERSION_STRING "4.5.1"

/* Opaque ABI handles — internal layouts may change without breaking binary compatibility */
typedef struct katsya_model katsya_model_t;
typedef struct katsya_ctx   katsya_ctx_t;
typedef struct katsya_lora  katsya_lora_t;

typedef struct {
    int      max_tokens;
    float    temperature;
    int      top_k;
    float    top_p;
    float    min_p;
    float    repeat_penalty;
    uint64_t seed;
    bool     raw_prompt;       /* true = tokenize prompt verbatim; false = wrap in chat template */
    bool     enable_thinking;  /* true = allow <think> reasoning block if supported by model */
} katsya_gen_params_t;

/* Streaming callback invoked for each generated token's raw UTF-8 bytes.
 * Return non-zero to abort generation early. */
typedef int (*katsya_token_cb)(const char *bytes, size_t len, void *user_data);

/* Library version & active SIMD kernel description */
int         katsya_abi_version(void);
const char *katsya_version(void);
const char *katsya_simd_info(void);

/* Default generation parameters */
katsya_gen_params_t katsya_default_params(void);

/* Open/close a GGUF model (mmap + metadata + tokenizer). Returns NULL on failure. */
katsya_model_t *katsya_model_open(const char *gguf_path);
void            katsya_model_close(katsya_model_t *model);

/* Model metadata queries */
const char *katsya_model_arch(const katsya_model_t *model);
int         katsya_model_n_layers(const katsya_model_t *model);
int         katsya_model_n_embd(const katsya_model_t *model);
int         katsya_model_vocab_size(const katsya_model_t *model);

/* Create/destroy an inference context (KV cache + scratch + worker pool).
 * kv_q8: -1 = auto (Q8_0 for dense GQA, FP16 for LFM3), 0 = FP16, 1 = Q8_0. */
katsya_ctx_t *katsya_ctx_create(const katsya_model_t *model, int ctx_len, int n_threads, int kv_q8);
void          katsya_ctx_destroy(katsya_ctx_t *ctx);
void          katsya_ctx_reset(katsya_ctx_t *ctx);
size_t        katsya_ctx_state_bytes(const katsya_ctx_t *ctx);

/* Load/close a standard llama.cpp-compatible GGUF LoRA adapter and hot-swap on any context.
 * Pass lora = NULL to detach and return to base model weights. */
katsya_lora_t *katsya_lora_open(const katsya_model_t *model, const char *lora_gguf_path, float scale);
void           katsya_lora_close(katsya_lora_t *lora);
int            katsya_lora_matched_pairs(const katsya_lora_t *lora);
int            katsya_lora_max_rank(const katsya_lora_t *lora);
void           katsya_ctx_set_lora(katsya_ctx_t *ctx, const katsya_lora_t *lora);

/* Tokenize / detokenize helpers */
int   katsya_tokenize(const katsya_model_t *model, const char *text, size_t text_len,
                      int32_t *out_ids, int max_ids, bool parse_special);
char *katsya_detokenize(const katsya_model_t *model, const int32_t *ids, int n_ids, bool skip_special);

/* Generate text from a prompt. Returns number of generated tokens (>=0), or -1 on error. */
int katsya_generate(katsya_ctx_t *ctx, const char *prompt, const katsya_gen_params_t *params,
                    katsya_token_cb cb, void *user_data);

#ifdef __cplusplus
}
#endif

#endif /* KATSYA_H */
