#include "fork_join_model.h"
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>

/* ── Deque operations ────────────────────────────────────────────────── */

void fj_deque_init(fj_deque_t *dq)
{
    memset(dq, 0, sizeof(*dq));
    dq->capacity = FJ_DEQUE_CAP;
    dq->top      = 0;
    dq->bottom   = 0;
}

int fj_deque_push_bottom(fj_deque_t *dq, fj_task_t task)
{
    if (fj_deque_size(dq) >= dq->capacity) return -1;
    dq->tasks[dq->bottom] = task;
    dq->bottom = (dq->bottom + 1) % dq->capacity;
    return 0;
}

int fj_deque_pop_bottom(fj_deque_t *dq, fj_task_t *out)
{
    if (fj_deque_size(dq) == 0) return -1;
    dq->bottom = (dq->bottom - 1 + dq->capacity) % dq->capacity;
    *out = dq->tasks[dq->bottom];
    return 0;
}

int fj_deque_steal_top(fj_deque_t *dq, fj_task_t *out)
{
    if (fj_deque_size(dq) == 0) return -1;
    *out = dq->tasks[dq->top];
    dq->top = (dq->top + 1) % dq->capacity;
    return 0;
}

int fj_deque_empty(const fj_deque_t *dq)
{
    return fj_deque_size(dq) == 0;
}

int fj_deque_size(const fj_deque_t *dq)
{
    if (dq->bottom >= dq->top) {
        return dq->bottom - dq->top;
    }
    return dq->capacity - dq->top + dq->bottom;
}

/* ── Thread pool internals ───────────────────────────────────────────── */

typedef struct {
    fj_thread_pool_t *pool;
    int               worker_id;
    pthread_t         thread;
} worker_ctx_t;

static fj_thread_pool_t *g_active_pool = NULL;

static void *worker_loop(void *arg)
{
    worker_ctx_t *ctx = (worker_ctx_t *)arg;
    fj_thread_pool_t *pool = ctx->pool;
    fj_worker_t *me = &pool->workers[ctx->worker_id];
    int attempts = 0;

    me->running = 1;

    while (!pool->shutdown) {
        fj_task_t task;
        int got_work = 0;

        /* 1. Try own deque first */
        if (fj_deque_pop_bottom(&me->deque, &task) == 0) {
            got_work = 1;
        }

        /* 2. Try stealing from another worker */
        if (!got_work) {
            int victim = (ctx->worker_id + 1 + attempts) % pool->num_workers;
            fj_worker_t *v = &pool->workers[victim];
            me->steal_attempts++;

            if (fj_deque_steal_top(&v->deque, &task) == 0) {
                got_work = 1;
                me->tasks_stolen++;
            }
            attempts++;
        } else {
            attempts = 0;
        }

        if (got_work) {
            task.func(task.arg);
            me->tasks_executed++;
            __sync_fetch_and_add(&pool->tasks_completed, 1);
        } else {
            /* yield CPU to avoid busy-waiting */
            struct timespec ts = {0, 100000}; /* 100 us */
            nanosleep(&ts, NULL);
        }
    }

    me->running = 0;
    return NULL;
}

int fj_pool_init(fj_thread_pool_t *pool, int num_workers)
{
    int i;
    worker_ctx_t *ctxs;

    if (num_workers <= 0 || num_workers > FJ_MAX_WORKERS) return -1;

    memset(pool, 0, sizeof(*pool));
    pool->num_workers = num_workers;
    pool->shutdown = 0;
    pool->tasks_submitted = 0;
    pool->tasks_completed = 0;
    g_active_pool = pool;

    for (i = 0; i < num_workers; i++) {
        pool->workers[i].id = i;
        fj_deque_init(&pool->workers[i].deque);
        pool->workers[i].pool = pool;
    }

    ctxs = (worker_ctx_t *)calloc((size_t)num_workers, sizeof(worker_ctx_t));
    if (!ctxs) return -1;

    for (i = 0; i < num_workers; i++) {
        ctxs[i].pool      = pool;
        ctxs[i].worker_id = i;
        pthread_create(&pool->threads[i], NULL, worker_loop, &ctxs[i]);
        pool->threads_started++;
    }

    free(ctxs);  /* workers don't need ctxs after startup */

    return 0;
}

void fj_pool_shutdown(fj_thread_pool_t *pool)
{
    int i;
    pool->shutdown = 1;
    /* Give workers time to notice shutdown flag */
    {
        struct timespec ts = {0, 100000000}; /* 100 ms */
        nanosleep(&ts, NULL);
    }
    g_active_pool = NULL;
    /* Join all worker threads to ensure clean shutdown */
    for (i = 0; i < pool->threads_started; i++) {
        pthread_join(pool->threads[i], NULL);
    }
    pool->threads_started = 0;
}

int fj_pool_submit(fj_thread_pool_t *pool, fj_work_fn func, void *arg)
{
    fj_task_t task;
    int target;

    task.func = func;
    task.arg  = arg;

    __sync_fetch_and_add(&pool->tasks_submitted, 1);

    /* simple round-robin distribution */
    {
        static int round_robin = 0;
        target = round_robin % pool->num_workers;
        round_robin++;
    }

    return fj_deque_push_bottom(&pool->workers[target].deque, task);
}

int fj_pool_fork_join(fj_thread_pool_t *pool,
                      fj_work_fn func, void **args, int num_tasks)
{
    int i;

    for (i = 0; i < num_tasks; i++) {
        int ret = fj_pool_submit(pool, func, args[i]);
        if (ret != 0) return -1;
    }

    /* Wait until all submitted tasks are completed */
    {
        int max_wait = 2000;
        int wait_count = 0;
        while (wait_count < max_wait) {
            if (pool->tasks_completed >= pool->tasks_submitted) break;
            {
                struct timespec ts = {0, 500000}; /* 0.5 ms */
                nanosleep(&ts, NULL);
            }
            wait_count++;
        }
    }

    return 0;
}

void fj_pool_wait_all(fj_thread_pool_t *pool)
{
    int i, total;
    do {
        total = 0;
        for (i = 0; i < pool->num_workers; i++) {
            total += fj_deque_size(&pool->workers[i].deque);
        }
        if (total > 0) {
            struct timespec ts = {0, 1000000};
            nanosleep(&ts, NULL);
        }
    } while (total > 0);
}

/* ── Direct fork/join (no pool) ──────────────────────────────────────── */

typedef struct {
    fj_work_fn  func;
    void       *arg;
} direct_work_t;

static void *direct_worker(void *arg)
{
    direct_work_t *w = (direct_work_t *)arg;
    if (w->func) w->func(w->arg);
    return NULL;
}

int fj_fork_join_direct(int num_workers, fj_work_fn func, void **args)
{
    pthread_t *threads;
    direct_work_t *works;
    int i;

    if (num_workers <= 0 || !func) return -1;

    threads = (pthread_t *)malloc((size_t)num_workers * sizeof(pthread_t));
    works   = (direct_work_t *)malloc((size_t)num_workers * sizeof(direct_work_t));
    if (!threads || !works) {
        free(threads); free(works);
        return -1;
    }

    for (i = 0; i < num_workers; i++) {
        works[i].func = func;
        works[i].arg  = args ? args[i] : NULL;
        pthread_create(&threads[i], NULL, direct_worker, &works[i]);
    }

    for (i = 0; i < num_workers; i++) {
        pthread_join(threads[i], NULL);
    }

    free(threads);
    free(works);
    return 0;
}

/* ── Scheduler ───────────────────────────────────────────────────────── */

int fj_scheduler_init(fj_scheduler_t *sched, int num_workers)
{
    memset(sched, 0, sizeof(*sched));
    sched->active = 1;
    return fj_pool_init(&sched->pool, num_workers);
}

void fj_scheduler_destroy(fj_scheduler_t *sched)
{
    sched->active = 0;
    fj_pool_shutdown(&sched->pool);
}

int fj_scheduler_spawn(fj_scheduler_t *sched, fj_work_fn func, void *arg)
{
    if (!sched->active) return -1;
    return fj_pool_submit(&sched->pool, func, arg);
}

int fj_scheduler_sync(fj_scheduler_t *sched)
{
    if (!sched->active) return -1;
    fj_pool_wait_all(&sched->pool);
    return 0;
}
