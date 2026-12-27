#include "lfm3_sampler.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t xorshift64star(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static float rand_f32(uint64_t *state) {
    return (float)(xorshift64star(state) >> 40) * (1.0f / 16777216.0f);
}

void lfm3_sampler_init(lfm3_sampler_t *s, float temp, int top_k, float top_p,
                       float min_p, float repeat_penalty, uint64_t seed) {
    s->temperature    = temp;
    s->top_k          = top_k;
    s->top_p          = top_p;
    s->min_p          = min_p;
    s->repeat_penalty = repeat_penalty > 0.0f ? repeat_penalty : 1.0f;
    s->repeat_window  = 64;
    s->rng_state      = seed ? seed : 0xCAFEBABE12345678ULL;
}

typedef struct {
    int32_t id;
    float   prob;
} prob_idx_t;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const prob_idx_t *)a)->prob;
    float pb = ((const prob_idx_t *)b)->prob;
    return (pb > pa) - (pb < pa);
}

int32_t lfm3_sample(lfm3_sampler_t *s, float *logits, int n_vocab,
                    const int32_t *recent_tokens, int n_recent) {
    /* Apply repetition penalty */
    if (s->repeat_penalty != 1.0f && recent_tokens && n_recent > 0) {
        int start = n_recent > s->repeat_window ? n_recent - s->repeat_window : 0;
        for (int i = start; i < n_recent; i++) {
            int32_t tid = recent_tokens[i];
            if (tid >= 0 && tid < n_vocab) {
                /* Avoid penalizing the same token multiple times in one step */
                int seen = 0;
                for (int j = start; j < i; j++) {
                    if (recent_tokens[j] == tid) { seen = 1; break; }
                }
                if (!seen) {
                    if (logits[tid] > 0.0f) logits[tid] /= s->repeat_penalty;
                    else                    logits[tid] *= s->repeat_penalty;
                }
            }
        }
    }

    /* Fast path: greedy argmax */
    if (s->temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < n_vocab; i++) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    /* Temperature scaling + top-K pre-selection */
    float inv_temp = 1.0f / s->temperature;
    int k = (s->top_k > 0 && s->top_k < n_vocab) ? s->top_k : 256;
    if (k > n_vocab) k = n_vocab;

    /* Find top-k candidates with a simple min-threshold scan */
    prob_idx_t *cands = (prob_idx_t *)malloc((size_t)k * sizeof(prob_idx_t));
    if (!cands) return 0;

    int filled = 0;
    float min_in_heap = -1e30f;
    int min_pos = 0;
    for (int i = 0; i < n_vocab; i++) {
        float v = logits[i] * inv_temp;
        if (filled < k) {
            cands[filled].id   = i;
            cands[filled].prob = v;
            if (filled == 0 || v < min_in_heap) {
                min_in_heap = v;
                min_pos = filled;
            }
            filled++;
        } else if (v > min_in_heap) {
            cands[min_pos].id   = i;
            cands[min_pos].prob = v;
            /* Recompute minimum in cands */
            min_in_heap = cands[0].prob;
            min_pos = 0;
            for (int j = 1; j < k; j++) {
                if (cands[j].prob < min_in_heap) {
                    min_in_heap = cands[j].prob;
                    min_pos = j;
                }
            }
        }
    }

    qsort(cands, (size_t)filled, sizeof(prob_idx_t), cmp_prob_desc);

    float max_l = cands[0].prob;
    float sum = 0.0f;
    for (int i = 0; i < filled; i++) {
        cands[i].prob = expf(cands[i].prob - max_l);
        sum += cands[i].prob;
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < filled; i++) cands[i].prob *= inv_sum;

    /* Min-p filter */
    int keep = filled;
    if (s->min_p > 0.0f) {
        float thresh = cands[0].prob * s->min_p;
        keep = 1;
        while (keep < filled && cands[keep].prob >= thresh) keep++;
    }

    /* Top-p (nucleus) filter */
    if (s->top_p > 0.0f && s->top_p < 1.0f) {
        float cum = 0.0f;
        int pkeep = 0;
        for (int i = 0; i < keep; i++) {
            cum += cands[i].prob;
            pkeep = i + 1;
            if (cum >= s->top_p) break;
        }
        keep = pkeep;
    }

    /* Renormalize and sample */
    float kept_sum = 0.0f;
    for (int i = 0; i < keep; i++) kept_sum += cands[i].prob;
    float r = rand_f32(&s->rng_state) * kept_sum;
    float acc = 0.0f;
    int32_t chosen = cands[0].id;
    for (int i = 0; i < keep; i++) {
        acc += cands[i].prob;
        if (r <= acc) {
            chosen = cands[i].id;
            break;
        }
    }

    free(cands);
    return chosen;
}
