#ifndef FORK_JOIN_MODEL_H
#define FORK_JOIN_MODEL_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Fork-Join Model ────────────────────────────────────────────────────
 * Fork:   main thread spawns worker threads.
 * Join:   main thread waits for all workers to finish.
 *
 * Thread Pool:
 *   Pre-create N worker threads. Workers block on a task queue.
 *   When a task is submitted, one worker dequeues and executes it.
 *   Avoids thread creation/destruction overhead.
 *
 * Work Stealing:
 *   Each worker has its own double-ended queue (deque).
 *   Worker pushes/pops from the bottom of its own deque (LIFO).
 *   Idle worker steals from the top of another worker's deque (FIFO).
 *   This minimizes contention: owner only touches bottom, thieves
 *   only touch top.  Provably efficient — Cilk-style scheduling.
 * ──────────────────────────────────────────────────────────────────────── */

#define FJ_MAX_WORKERS  64
#define FJ_DEQUE_CAP    1024

/* ── Task / Work item ─────────────────────────────────────────────────── */
typedef void (*fj_work_fn)(void *arg);

typedef struct fj_task {
    fj_work_fn  func;
    void       *arg;
} fj_task_t;

/* ── Work-stealing deque ──────────────────────────────────────────────── */
typedef struct fj_deque {
    fj_task_t   tasks[FJ_DEQUE_CAP];
    int         top;      /* steal from here */
    int         bottom;   /* push/pop from here */
    int         capacity;
} fj_deque_t;

void  fj_deque_init(fj_deque_t *dq);
int   fj_deque_push_bottom(fj_deque_t *dq, fj_task_t task);
int   fj_deque_pop_bottom(fj_deque_t *dq, fj_task_t *out);
int   fj_deque_steal_top(fj_deque_t *dq, fj_task_t *out);
int   fj_deque_empty(const fj_deque_t *dq);
int   fj_deque_size(const fj_deque_t *dq);

/* ── Worker thread ────────────────────────────────────────────────────── */
typedef struct fj_worker {
    int         id;
    fj_deque_t  deque;
    int         running;
    /* global pool reference */
    void       *pool;
    /* statistics */
    int64_t     tasks_executed;
    int64_t     tasks_stolen;
    int64_t     steal_attempts;
} fj_worker_t;

/* ── Thread pool ──────────────────────────────────────────────────────── */
typedef struct fj_thread_pool {
    int           num_workers;
    fj_worker_t   workers[FJ_MAX_WORKERS];
    pthread_t     threads[FJ_MAX_WORKERS];
    int volatile  shutdown;
    int           threads_started;
    int volatile  tasks_submitted;   /* total tasks submitted */
    int volatile  tasks_completed;   /* total tasks completed */
} fj_thread_pool_t;

int  fj_pool_init(fj_thread_pool_t *pool, int num_workers);
void fj_pool_shutdown(fj_thread_pool_t *pool);

/* Submit a task. Returns 0 on success. */
int  fj_pool_submit(fj_thread_pool_t *pool, fj_work_fn func, void *arg);

/* Submit N tasks and wait for all to complete (fork-join pattern). */
int  fj_pool_fork_join(fj_thread_pool_t *pool,
                       fj_work_fn func, void **args, int num_tasks);

/* Wait until all pending tasks are done. */
void fj_pool_wait_all(fj_thread_pool_t *pool);

/* Simple fork/join without a pool (pthreads directly).
 * func is called by each of num_workers threads with arg[i]. */
int  fj_fork_join_direct(int num_workers, fj_work_fn func, void **args);

/* ── Work-stealing scheduler ──────────────────────────────────────────── */
typedef struct fj_scheduler {
    fj_thread_pool_t pool;
    int              active;
} fj_scheduler_t;

int  fj_scheduler_init(fj_scheduler_t *sched, int num_workers);
void fj_scheduler_destroy(fj_scheduler_t *sched);

/* Submit a parent task that may spawn child tasks */
int  fj_scheduler_spawn(fj_scheduler_t *sched, fj_work_fn func, void *arg);

/* Synchronise: wait for all spawned children of current task */
int  fj_scheduler_sync(fj_scheduler_t *sched);

#ifdef __cplusplus
}
#endif

#endif /* FORK_JOIN_MODEL_H */
