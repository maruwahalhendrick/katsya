#include "lfm3_pool.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(__arm__)
#define CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define CPU_PAUSE() ((void)0)
#endif

/* Adaptive short spin-wait between consecutive matmuls; override with KATSYA_SPIN_ITERS=0
 * on battery-constrained devices to sleep immediately via condvar. */
#define LFM3_DEFAULT_SPIN_ITERS 8000

struct lfm3_pool {
    int             n_threads;
    int             n_spawned;
    int             spin_iters;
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
            int max_spins = pool->spin_iters;
            while (cur_gen == last_gen && spins < max_spins) {
                if (atomic_load_explicit(&pool->stop, memory_order_acquire)) return NULL;
                CPU_PAUSE();
                cur_gen = atomic_load_explicit(&pool->gen, memory_order_acquire);
                spins++;
            }
            if (cur_gen == last_gen) {
                pthread_mutex_lock(&pool->mu);
                /* Dekker seq_cst handoff paired with lfm3_pool_run() prevents store-load
                 * reordering lost-wakeup deadlocks on weak memory models (ARM64 / RISC-V). */
                atomic_fetch_add_explicit(&pool->sleeping_count, 1, memory_order_seq_cst);
                while ((cur_gen = atomic_load_explicit(&pool->gen, memory_order_seq_cst)) == last_gen) {
                    if (atomic_load_explicit(&pool->stop, memory_order_seq_cst)) {
                        atomic_fetch_sub_explicit(&pool->sleeping_count, 1, memory_order_seq_cst);
                        pthread_mutex_unlock(&pool->mu);
                        return NULL;
                    }
                    pthread_cond_wait(&pool->cv, &pool->mu);
                }
                atomic_fetch_sub_explicit(&pool->sleeping_count, 1, memory_order_seq_cst);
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

    pool->n_threads  = n_threads;
    pool->n_spawned  = 0;
    pool->spin_iters = LFM3_DEFAULT_SPIN_ITERS;

    const char *env_spin = getenv("KATSYA_SPIN_ITERS");
    if (env_spin && env_spin[0]) {
        int v = atoi(env_spin);
        pool->spin_iters = v >= 0 ? v : 0;
    }

    if (pthread_mutex_init(&pool->mu, NULL) != 0) {
        free(pool);
        return NULL;
    }
    if (pthread_cond_init(&pool->cv, NULL) != 0) {
        pthread_mutex_destroy(&pool->mu);
        free(pool);
        return NULL;
    }
    atomic_init(&pool->gen, 0);
    atomic_init(&pool->done_count, 0);
    atomic_init(&pool->sleeping_count, 0);
    atomic_init(&pool->stop, 0);

    if (n_threads > 1) {
        pool->threads = (pthread_t *)calloc((size_t)(n_threads - 1), sizeof(pthread_t));
        if (!pool->threads) {
            pthread_cond_destroy(&pool->cv);
            pthread_mutex_destroy(&pool->mu);
            free(pool);
            return NULL;
        }
        for (int i = 1; i < n_threads; i++) {
            worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
            if (!wa) {
                lfm3_pool_destroy(pool);
                return NULL;
            }
            wa->pool = pool;
            wa->tid  = i;
            if (pthread_create(&pool->threads[i - 1], NULL, worker_main, wa) != 0) {
                free(wa);
                lfm3_pool_destroy(pool);
                return NULL;
            }
            pool->n_spawned++;
        }
    }
    return pool;
}

void lfm3_pool_destroy(lfm3_pool_t *pool) {
    if (!pool) return;
    atomic_store_explicit(&pool->stop, 1, memory_order_seq_cst);
    pthread_mutex_lock(&pool->mu);
    atomic_fetch_add_explicit(&pool->gen, 1, memory_order_seq_cst);
    pthread_cond_broadcast(&pool->cv);
    pthread_mutex_unlock(&pool->mu);

    for (int i = 0; i < pool->n_spawned; i++) {
        pthread_join(pool->threads[i], NULL);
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
    /* seq_cst store of gen before seq_cst load of sleeping_count guarantees
     * total visibility order across ARM64/RISC-V/x86-64 (no lost wakeups). */
    atomic_fetch_add_explicit(&pool->gen, 1, memory_order_seq_cst);

    if (atomic_load_explicit(&pool->sleeping_count, memory_order_seq_cst) > 0) {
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
