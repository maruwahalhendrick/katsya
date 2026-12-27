#ifndef LFM3_SAMPLER_H
#define LFM3_SAMPLER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float    temperature;    /* <= 0.0f means greedy argmax */
    int      top_k;          /* <= 0 disables top-k */
    float    top_p;          /* >= 1.0f disables top-p */
    float    min_p;          /* <= 0.0f disables min-p */
    float    repeat_penalty; /* 1.0f disables repeat penalty */
    int      repeat_window;  /* number of recent tokens to penalize */
    uint64_t rng_state;
} lfm3_sampler_t;

void    lfm3_sampler_init(lfm3_sampler_t *s, float temp, int top_k, float top_p,
                          float min_p, float repeat_penalty, uint64_t seed);

int32_t lfm3_sample(lfm3_sampler_t *s, float *logits, int n_vocab,
                    const int32_t *recent_tokens, int n_recent);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_SAMPLER_H */
