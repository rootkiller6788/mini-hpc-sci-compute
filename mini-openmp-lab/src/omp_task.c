#include "omp_task.h"
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

void tk_demo_task_basic(int n)
{
    printf("[task_basic] n=%d\n", n);
#pragma omp parallel
    {
#pragma omp single
        {
            int i;
            for (i = 0; i < n; i++) {
#pragma omp task
                {
                    int tid = omp_get_thread_num();
                    printf("  task i=%d by thread %d\n", i, tid);
                }
            }
        }
    }
}

void tk_demo_taskwait(int n)
{
    printf("[taskwait] n=%d\n", n);
#pragma omp parallel
    {
#pragma omp single
        {
            int i;
            for (i = 0; i < n; i++) {
#pragma omp task
                {
                    int tid = omp_get_thread_num();
                    printf("  phase1 task i=%d by t%d\n", i, tid);
                }
            }
#pragma omp taskwait
            printf("  taskwait done — all phase1 complete\n");
            for (i = 0; i < n; i++) {
#pragma omp task
                {
                    int tid = omp_get_thread_num();
                    printf("  phase2 task i=%d by t%d\n", i, tid);
                }
            }
        }
    }
}

void tk_demo_taskgroup(int n)
{
    printf("[taskgroup] n=%d\n", n);
#pragma omp parallel
    {
#pragma omp single
        {
#pragma omp taskgroup
            {
                int i;
                for (i = 0; i < n; i++) {
#pragma omp task
                    {
                        int tid = omp_get_thread_num();
                        printf("  group task i=%d by t%d\n", i, tid);
                    }
                }
            }
            printf("  taskgroup complete — all children done\n");
        }
    }
}

void tk_demo_depend_inout(int n)
{
    int x = 0;
    printf("[depend] n=%d\n", n);
#pragma omp parallel
    {
#pragma omp single
        {
#pragma omp task depend(out: x)
            {
                printf("  Task A: initialize x = 42\n");
                x = 42;
            }
#pragma omp task depend(in: x)
            {
                printf("  Task B: read x = %d\n", x);
            }
#pragma omp task depend(inout: x)
            {
                printf("  Task C: x from %d to %d\n", x, x * 2);
                x *= 2;
            }
#pragma omp task depend(in: x)
            {
                printf("  Task D: final x = %d\n", x);
            }
        }
    }
}

void tk_demo_taskloop(int n, int grainsize)
{
    int i;
    printf("[taskloop] n=%d grainsize=%d\n", n, grainsize);
#pragma omp parallel
    {
#pragma omp single
        {
#pragma omp taskloop grainsize(grainsize)
            for (i = 0; i < n; i++) {
                int tid = omp_get_thread_num();
                printf("  taskloop i=%d t%d\n", i, tid);
            }
        }
    }
}

void tk_demo_taskyield(int n)
{
    printf("[taskyield] n=%d\n", n);
#pragma omp parallel
    {
#pragma omp single
        {
            int i;
            for (i = 0; i < n; i++) {
#pragma omp task
                {
                    int tid = omp_get_thread_num();
                    printf("  task i=%d t%d started\n", i, tid);
#pragma omp taskyield
                    printf("  task i=%d t%d resumed\n", i, tid);
                }
            }
        }
    }
}

void tk_demo_untied(int n)
{
    printf("[untied] n=%d (tasks can migrate across threads)\n", n);
#pragma omp parallel
    {
#pragma omp single
        {
            int i;
            for (i = 0; i < n; i++) {
#pragma omp task untied
                {
                    int tid1 = omp_get_thread_num();
                    int j;
                    for (j = 0; j < 100000; j++) { }
                    int tid2 = omp_get_thread_num();
                    printf("  untied i=%d t1=%d t2=%d %s\n",
                           i, tid1, tid2,
                           (tid1 == tid2) ? "STAYED" : "MIGRATED");
                }
            }
        }
    }
}
