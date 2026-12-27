#ifndef LFM3_POOL_H
#define LFM3_POOL_H

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*lfm3_task_fn)(int tid, int n_threads, void *arg);

typedef struct lfm3_pool lfm3_pool_t;

lfm3_pool_t *lfm3_pool_create(int n_threads);
void         lfm3_pool_destroy(lfm3_pool_t *pool);
int          lfm3_pool_num_threads(const lfm3_pool_t *pool);

/* Run fn(tid, n_threads, arg) across all threads (including caller as tid=0) */
void         lfm3_pool_run(lfm3_pool_t *pool, lfm3_task_fn fn, void *arg);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_POOL_H */
