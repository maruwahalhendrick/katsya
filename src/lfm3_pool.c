#include "lfm3_pool.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() ((void)0)
#endif

/* Stay hot in spin-wait between layers (~1-2ms of pause iterations) so
 * consecutive matmuls in a token pay ZERO mutex / condvar syscall overhead! */
#define LFM3_SPIN_ITERS 60000

struct lfm3_pool {
    int             n_threads;
    pthread_t      *threads;
    pthread_mutex_t mu;
    pthread_cond_t  cv;

    lfm3_task_fn    fn;
    void           *arg;

    _Atomic uint64_t gen;
    _Atomic int      done_count;
    _Atomic int      sleeping_count;
    _Atomic int      stop;
};

typedef struct {
    lfm3_pool_t *pool;
    int          tid;
} worker_arg_t;

static void *worker_main(void *p) {
    worker_arg_t *wa = (worker_arg_t *)p;
    lfm3_pool_t *pool = wa->pool;
    int tid = wa->tid;
    free(wa);

    uint64_t last_gen = 0;
    for (;;) {
        uint64_t cur_gen = atomic_load_explicit(&pool->gen, memory_order_acquire);
        if (cur_gen == last_gen) {
            int spins = 0;
            while (cur_gen == last_gen && spins < LFM3_SPIN_ITERS) {
                if (atomic_load_explicit(&pool->stop, memory_order_relaxed)) return NULL;
                CPU_PAUSE();
                cur_gen = atomic_load_explicit(&pool->gen, memory_order_acquire);
                spins++;
            }
            if (cur_gen == last_gen) {
                pthread_mutex_lock(&pool->mu);
                atomic_fetch_add_explicit(&pool->sleeping_count, 1, memory_order_release);
                while ((cur_gen = atomic_load_explicit(&pool->gen, memory_order_acquire)) == last_gen) {
                    if (atomic_load_explicit(&pool->stop, memory_order_relaxed)) {
                        atomic_fetch_sub_explicit(&pool->sleeping_count, 1, memory_order_relaxed);
                        pthread_mutex_unlock(&pool->mu);
                        return NULL;
                    }
                    pthread_cond_wait(&pool->cv, &pool->mu);
                }
                atomic_fetch_sub_explicit(&pool->sleeping_count, 1, memory_order_relaxed);
                pthread_mutex_unlock(&pool->mu);
            }
        }
        if (atomic_load_explicit(&pool->stop, memory_order_acquire)) return NULL;

        last_gen = cur_gen;
        pool->fn(tid, pool->n_threads, pool->arg);
        atomic_fetch_add_explicit(&pool->done_count, 1, memory_order_release);
    }
}

lfm3_pool_t *lfm3_pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    lfm3_pool_t *pool = (lfm3_pool_t *)calloc(1, sizeof(lfm3_pool_t));
    if (!pool) return NULL;
    pool->n_threads = n_threads;
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->cv, NULL);
    atomic_init(&pool->gen, 0);
    atomic_init(&pool->done_count, 0);
    atomic_init(&pool->sleeping_count, 0);
    atomic_init(&pool->stop, 0);

    if (n_threads > 1) {
        pool->threads = (pthread_t *)calloc((size_t)(n_threads - 1), sizeof(pthread_t));
        for (int i = 1; i < n_threads; i++) {
            worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
            wa->pool = pool;
            wa->tid  = i;
            pthread_create(&pool->threads[i - 1], NULL, worker_main, wa);
        }
    }
    return pool;
}

void lfm3_pool_destroy(lfm3_pool_t *pool) {
    if (!pool) return;
    atomic_store_explicit(&pool->stop, 1, memory_order_release);
    pthread_mutex_lock(&pool->mu);
    atomic_fetch_add_explicit(&pool->gen, 1, memory_order_acq_rel);
    pthread_cond_broadcast(&pool->cv);
    pthread_mutex_unlock(&pool->mu);

    for (int i = 1; i < pool->n_threads; i++) {
        pthread_join(pool->threads[i - 1], NULL);
    }
    free(pool->threads);
    pthread_cond_destroy(&pool->cv);
    pthread_mutex_destroy(&pool->mu);
    free(pool);
}

int lfm3_pool_num_threads(const lfm3_pool_t *pool) {
    return pool ? pool->n_threads : 1;
}

void lfm3_pool_run(lfm3_pool_t *pool, lfm3_task_fn fn, void *arg) {
    if (!pool || pool->n_threads <= 1) {
        fn(0, 1, arg);
        return;
    }
    pool->fn  = fn;
    pool->arg = arg;
    atomic_store_explicit(&pool->done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&pool->gen, 1, memory_order_release);

    /* Fast path: skip mutex & cond_broadcast completely if all workers are actively spinning! */
    if (atomic_load_explicit(&pool->sleeping_count, memory_order_acquire) > 0) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv);
        pthread_mutex_unlock(&pool->mu);
    }

    fn(0, pool->n_threads, arg);

    int expected = pool->n_threads - 1;
    while (atomic_load_explicit(&pool->done_count, memory_order_acquire) < expected) {
        CPU_PAUSE();
    }
}
