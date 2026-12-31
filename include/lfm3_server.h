#ifndef LFM3_SERVER_H
#define LFM3_SERVER_H

#include <stdbool.h>
#include "lfm3_model.h"
#include "lfm3_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *host;
    int         port;
    const char *api_key;     /* Optional Bearer token; NULL/empty = no auth */
    const char *model_name;  /* Reported in /v1/models and responses */
    const char *cors_origin; /* Optional CORS origin; NULL = omit Access-Control-Allow-Origin */
    const char *lora_dir;    /* Optional sandboxed directory enabling POST /v1/lora hot-swap */
    bool        default_thinking;
} lfm3_server_cfg_t;

int lfm3_server_run(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_tokenizer_t *tok,
                    const lfm3_server_cfg_t *cfg);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_SERVER_H */
