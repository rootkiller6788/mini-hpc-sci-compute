#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fork_join_model.h"

/* ── Sample work function ────────────────────────────────────────────── */
static void do_work(void *arg)
{
    int id = arg ? *(int *)arg : -1;
    printf("  Worker processing task id=%d\n", id);
}

/* ── Matrix multiply helper (simulated work) ─────────────────────────── */
static void matrix_row_work(void *arg)
{
    int row = arg ? *(int *)arg : 0;
    /* simulate work */
    volatile double x = 0.0;
    volatile int k;
    for (k = 0; k < 1000; k++) {
        x += (double)(row + k) * 0.001;
    }
    (void)x;
    printf("  Row %d done.\n", row);
}

int main(void)
{
    printf("=== mini-parallel-compute: Fork-Join Model ===\n\n");

    /* ── 1. Direct fork/join ───────────────────────────────────────── */
    printf("1. Direct Fork-Join (3 workers):\n");
    {
        int ids[3] = {0, 1, 2};
        void *args[3] = {&ids[0], &ids[1], &ids[2]};
        fj_fork_join_direct(3, do_work, args);
    }

    /* ── 2. Thread pool creation ───────────────────────────────────── */
    printf("\n2. Thread Pool (4 workers):\n");
    {
        fj_thread_pool_t pool;
        if (fj_pool_init(&pool, 4) != 0) {
            printf("   ERROR: pool init failed\n");
        } else {
            printf("   Pool created with %d workers\n", pool.num_workers);
            fj_pool_shutdown(&pool);
            printf("   Pool shutdown.\n");
        }
    }

    /* ── 3. Submit tasks to pool ───────────────────────────────────── */
    printf("\n3. Task Submission to Pool:\n");
    {
        fj_thread_pool_t pool;
        int i;
        int ids[8];

        if (fj_pool_init(&pool, 4) != 0) {
            printf("   ERROR: pool init failed\n");
            goto skip_pool;
        }

        for (i = 0; i < 8; i++) {
            ids[i] = i;
        }

        /* submit 8 tasks */
        for (i = 0; i < 8; i++) {
            fj_pool_submit(&pool, do_work, &ids[i]);
        }

        fj_pool_wait_all(&pool);
        printf("   All 8 tasks submitted and completed.\n");

        /* stats */
        for (i = 0; i < pool.num_workers; i++) {
            printf("   Worker %d: executed=%lld  stolen=%lld\n",
                   i,
                   (long long)pool.workers[i].tasks_executed,
                   (long long)pool.workers[i].tasks_stolen);
        }

        fj_pool_shutdown(&pool);

skip_pool: ;
    }

    /* ── 4. Fork-join bulk submit ──────────────────────────────────── */
    printf("\n4. Fork-Join Bulk (matrix row example, 6 rows):\n");
    {
        fj_thread_pool_t pool;
        int rows[6] = {0, 1, 2, 3, 4, 5};
        void *args[6];

        if (fj_pool_init(&pool, 4) != 0) {
            printf("   ERROR: pool init failed\n");
            goto skip_bulk;
        }

        for (int i = 0; i < 6; i++) {
            args[i] = &rows[i];
        }

        fj_pool_fork_join(&pool, matrix_row_work, args, 6);
        printf("   All 6 rows processed.\n");

        fj_pool_shutdown(&pool);

skip_bulk: ;
    }

    /* ── 5. Work-stealing deque operations ──────────────────────────── */
    printf("\n5. Work-Stealing Deque:\n");
    {
        fj_deque_t dq;
        fj_task_t  task;
        int i;

        fj_deque_init(&dq);

        /* push 5 tasks */
        for (i = 0; i < 5; i++) {
            fj_task_t t = {do_work, NULL};
            fj_deque_push_bottom(&dq, t);
        }
        printf("   Pushed 5 tasks, deque size=%d\n", fj_deque_size(&dq));

        /* pop 2 from bottom */
        for (i = 0; i < 2; i++) {
            if (fj_deque_pop_bottom(&dq, &task) == 0) {
                printf("   Popped from bottom (size=%d)\n", fj_deque_size(&dq));
            }
        }

        /* steal 1 from top */
        if (fj_deque_steal_top(&dq, &task) == 0) {
            printf("   Stolen from top (size=%d)\n", fj_deque_size(&dq));
        }

        /* remaining */
        while (fj_deque_pop_bottom(&dq, &task) == 0) {
            printf("   Popped remaining (size became %d)\n", fj_deque_size(&dq));
        }
    }

    /* ── 6. Scheduler (work-stealing) ───────────────────────────────── */
    printf("\n6. Work-Stealing Scheduler:\n");
    {
        fj_scheduler_t sched;
        int ids[4] = {100, 101, 102, 103};
        int i;

        if (fj_scheduler_init(&sched, 4) != 0) {
            printf("   ERROR: scheduler init failed\n");
            goto skip_sched;
        }

        for (i = 0; i < 4; i++) {
            fj_scheduler_spawn(&sched, do_work, &ids[i]);
        }

        fj_scheduler_sync(&sched);
        printf("   All spawned tasks synchronized.\n");

        fj_scheduler_destroy(&sched);

skip_sched: ;
    }

    /* ── 7. Deque empty checks ──────────────────────────────────────── */
    printf("\n7. Deque Edge Cases:\n");
    {
        fj_deque_t dq;
        fj_task_t  task;

        fj_deque_init(&dq);
        printf("   Empty deque: empty=%d  size=%d\n",
               fj_deque_empty(&dq), fj_deque_size(&dq));
        printf("   Pop empty:  ret=%d (expected -1)\n",
               fj_deque_pop_bottom(&dq, &task));
        printf("   Steal empty: ret=%d (expected -1)\n",
               fj_deque_steal_top(&dq, &task));
    }

    printf("\nDone.\n");
    return 0;
}
