#include "katsya.h"
#include "lfm3_gguf.h"
#include "lfm3_lora.h"
#include "lfm3_model.h"
#include "lfm3_quant.h"
#include "lfm3_sampler.h"
#include "lfm3_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct katsya_model {
    gguf_file_t      gguf;
    lfm3_model_t     model;
    lfm3_tokenizer_t tok;
    bool             has_tok;
};

struct katsya_ctx {
    const katsya_model_t *owner;
    lfm3_ctx_t            inner;
};

struct katsya_lora {
    lfm3_lora_t inner;
};

int katsya_abi_version(void) {
    return KATSYA_ABI_VERSION;
}

const char *katsya_version(void) {
    return KATSYA_VERSION_STRING;
}

const char *katsya_simd_info(void) {
    return lfm3_simd_info();
}

katsya_gen_params_t katsya_default_params(void) {
    katsya_gen_params_t p;
    p.max_tokens      = 256;
    p.temperature     = 0.1f;
    p.top_k           = 40;
    p.top_p           = 0.95f;
    p.min_p           = 0.0f;
    p.repeat_penalty  = 1.1f;
    p.seed            = 42;
    p.raw_prompt      = false;
    p.enable_thinking = false;
    return p;
}

katsya_model_t *katsya_model_open(const char *gguf_path) {
    if (!gguf_path) return NULL;
    lfm3_quant_init();

    katsya_model_t *km = (katsya_model_t *)calloc(1, sizeof(katsya_model_t));
    if (!km) return NULL;

    if (gguf_open(&km->gguf, gguf_path) != 0) {
        free(km);
        return NULL;
    }
    if (lfm3_model_load(&km->model, &km->gguf) != 0) {
        gguf_close(&km->gguf);
        free(km);
        return NULL;
    }
    if (lfm3_tokenizer_init(&km->tok, &km->gguf) == 0) {
        km->has_tok = true;
    }
    return km;
}

void katsya_model_close(katsya_model_t *model) {
    if (!model) return;
    if (model->has_tok) lfm3_tokenizer_free(&model->tok);
    gguf_close(&model->gguf);
    free(model);
}

const char *katsya_model_arch(const katsya_model_t *model) {
    return model ? lfm3_arch_short(model->model.h.arch) : "unknown";
}

int katsya_model_n_layers(const katsya_model_t *model) {
    return model ? model->model.h.n_layer : 0;
}

int katsya_model_n_embd(const katsya_model_t *model) {
    return model ? model->model.h.n_embd : 0;
}

int katsya_model_vocab_size(const katsya_model_t *model) {
    return model ? model->model.h.n_vocab : 0;
}

katsya_ctx_t *katsya_ctx_create(const katsya_model_t *model, int ctx_len, int n_threads, int kv_q8) {
    if (!model || ctx_len < 8) return NULL;
    katsya_ctx_t *kc = (katsya_ctx_t *)calloc(1, sizeof(katsya_ctx_t));
    if (!kc) return NULL;

    bool use_q8 = (kv_q8 == 1) || (kv_q8 < 0 && model->model.h.arch != LFM3_ARCH_LFM3);
    if (lfm3_ctx_init(&kc->inner, &model->model, ctx_len, n_threads, use_q8) != 0) {
        free(kc);
        return NULL;
    }
    kc->owner = model;
    return kc;
}

void katsya_ctx_destroy(katsya_ctx_t *ctx) {
    if (!ctx) return;
    lfm3_ctx_free(&ctx->inner);
    free(ctx);
}

void katsya_ctx_reset(katsya_ctx_t *ctx) {
    if (!ctx || !ctx->owner) return;
    lfm3_ctx_reset(&ctx->inner, &ctx->owner->model);
}

size_t katsya_ctx_state_bytes(const katsya_ctx_t *ctx) {
    return ctx ? ctx->inner.state_bytes : 0;
}

katsya_lora_t *katsya_lora_open(const katsya_model_t *model, const char *lora_gguf_path, float scale) {
    if (!model || !lora_gguf_path) return NULL;
    katsya_lora_t *kl = (katsya_lora_t *)calloc(1, sizeof(katsya_lora_t));
    if (!kl) return NULL;
    if (lfm3_lora_load(&kl->inner, lora_gguf_path, &model->model, scale) != 0) {
        free(kl);
        return NULL;
    }
    return kl;
}

void katsya_lora_close(katsya_lora_t *lora) {
    if (!lora) return;
    lfm3_lora_free(&lora->inner);
    free(lora);
}

int katsya_lora_matched_pairs(const katsya_lora_t *lora) {
    return lora ? lora->inner.n_tensors_matched : 0;
}

int katsya_lora_max_rank(const katsya_lora_t *lora) {
    return lora ? lora->inner.max_rank : 0;
}

void katsya_ctx_set_lora(katsya_ctx_t *ctx, const katsya_lora_t *lora) {
    if (!ctx || !ctx->owner) return;
    lfm3_ctx_set_lora(&ctx->inner, &ctx->owner->model, lora ? &lora->inner : NULL);
}

int katsya_tokenize(const katsya_model_t *model, const char *text, size_t text_len,
                    int32_t *out_ids, int max_ids, bool parse_special) {
    if (!model || !model->has_tok || !text || !out_ids || max_ids <= 0) return -1;
    return lfm3_tokenize(&model->tok, text, text_len, out_ids, max_ids, parse_special);
}

char *katsya_detokenize(const katsya_model_t *model, const int32_t *ids, int n_ids, bool skip_special) {
    if (!model || !model->has_tok || !ids || n_ids < 0) return NULL;
    return lfm3_detokenize(&model->tok, ids, n_ids, skip_special);
}

int katsya_generate(katsya_ctx_t *ctx, const char *prompt, const katsya_gen_params_t *params,
                    katsya_token_cb cb, void *user_data) {
    if (!ctx || !ctx->owner || !ctx->owner->has_tok || !prompt) return -1;
    const katsya_model_t *km = ctx->owner;
    katsya_gen_params_t p = params ? *params : katsya_default_params();
    if (p.max_tokens <= 0) p.max_tokens = 1;

    char *full_prompt = NULL;
    if (p.raw_prompt) {
        full_prompt = strdup(prompt);
    } else {
        bool llama3_fmt = (km->tok.im_start_id < 0 && km->tok.eot_id >= 0);
        size_t cap = strlen(prompt) + 256;
        full_prompt = (char *)malloc(cap);
        if (full_prompt) {
            if (llama3_fmt) {
                snprintf(full_prompt, cap,
                         "%s<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                         lfm3_chat_bos(&km->model, true), prompt);
            } else {
                snprintf(full_prompt, cap,
                         "%s<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                         lfm3_chat_bos(&km->model, false), prompt,
                         lfm3_chat_think_prefix(&km->model, p.enable_thinking));
            }
        }
    }
    if (!full_prompt) return -1;

    int32_t *ids = (int32_t *)malloc((size_t)ctx->inner.max_ctx * sizeof(int32_t));
    if (!ids) { free(full_prompt); return -1; }
    int n_in = lfm3_tokenize(&km->tok, full_prompt, strlen(full_prompt), ids, ctx->inner.max_ctx - 4, true);
    free(full_prompt);
    if (n_in <= 0) { free(ids); return -1; }

    lfm3_ctx_reset(&ctx->inner, &km->model);
    float *logits = lfm3_forward_batch(&ctx->inner, &km->model, ids, n_in, true);
    free(ids);
    if (!logits) return -1;

    lfm3_sampler_t sampler;
    lfm3_sampler_init(&sampler, p.temperature, p.top_k, p.top_p, p.min_p, p.repeat_penalty, p.seed);

    int32_t *gen = (int32_t *)malloc((size_t)p.max_tokens * sizeof(int32_t));
    if (!gen) return -1;
    int n_gen = 0;

    for (int i = 0; i < p.max_tokens && ctx->inner.pos < ctx->inner.max_ctx - 1; i++) {
        int32_t next = lfm3_sample(&sampler, logits, km->model.h.n_vocab, gen, n_gen);
        if (next == km->tok.eos_id || next == km->tok.im_end_id || next == km->tok.eot_id) break;
        gen[n_gen++] = next;
        if (cb) {
            size_t plen = 0;
            const char *piece = lfm3_token_to_bytes(&km->tok, next, &plen);
            if (cb(piece, plen, user_data) != 0) break;
        }
        logits = lfm3_forward_token(&ctx->inner, &km->model, next, true);
        if (!logits) break;
    }

    free(gen);
    return n_gen;
}
