#include "reduction_critical.h"
#include <stdio.h>
#include <omp.h>

void rc_demo_reduction_ops(int n)
{
    int i;
    double sum = 0.0, prod = 1.0;
    int max_v = -1, min_v = n;
    printf("[reduction_ops] n=%d\n", n);
#pragma omp parallel for reduction(+:sum) reduction(*:prod) \
    reduction(max:max_v) reduction(min:min_v)
    for (i = 1; i <= n; i++) {
        sum += (double)i;
        prod *= (double)i;
        if (i > max_v) max_v = i;
        if (i < min_v) min_v = i;
    }
    printf("  sum=%12.0f prod=%12.6e max=%d min=%d\n", sum, prod, max_v, min_v);
}

void rc_demo_reduction_logical(int n)
{
    int i;
    int any_odd = 0;
    int all_positive = 1;
    printf("[reduction_logical] n=%d\n", n);
#pragma omp parallel for reduction(||:any_odd) reduction(&&:all_positive)
    for (i = 1; i <= n; i++) {
        if (i % 2 == 1) any_odd = 1;
        if (i <= 0) all_positive = 0;
    }
    printf("  any_odd=%d all_positive=%d\n", any_odd, all_positive);
}

void rc_demo_custom_reduction(void)
{
    int i;
    double arr[8] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    double total = 0.0;
    int n = 8;
    printf("[custom_reduction] manual reduction on array\n");
#pragma omp parallel for
    for (i = 0; i < n; i++) {
        double local = arr[i] * arr[i] + arr[i];
#pragma omp critical
        total += local;
    }
    printf("  total = %.2f\n", total);
}

void rc_demo_critical(int n, int nthreads)
{
    int i, counter = 0;
    omp_set_num_threads(nthreads);
    printf("[critical] n=%d threads=%d\n", n, nthreads);
#pragma omp parallel for
    for (i = 0; i < n; i++) {
#pragma omp critical
        {
            int tid = omp_get_thread_num();
            counter++;
            printf("  critical tid=%d counter=%d\n", tid, counter);
        }
    }
    printf("[critical] final counter=%d (expect %d)\n", counter, n);
}

void rc_demo_atomic_inc(int n, int nthreads)
{
    int i, counter = 0;
    omp_set_num_threads(nthreads);
    printf("[atomic_inc] n=%d threads=%d\n", n, nthreads);
#pragma omp parallel for
    for (i = 0; i < n; i++) {
#pragma omp atomic
        counter++;
    }
    printf("[atomic_inc] final counter=%d (expect %d)\n", counter, n);
}

void rc_demo_atomic_cas(int n, int nthreads)
{
    int i, max_val = -1;
    omp_set_num_threads(nthreads);
    printf("[atomic_cas] n=%d threads=%d\n", n, nthreads);
#pragma omp parallel for
    for (i = 0; i < n; i++) {
        int local = i;
        int done = 0;
        while (!done) {
            int old;
            /* Read current max atomically */
#pragma omp atomic read
            old = max_val;
            if (local <= old) {
                done = 1;
            } else {
                /* Attempt CAS: if max_val still equals old, update it */
#pragma omp critical
                {
                    if (max_val == old) {
                        max_val = local;
                        done = 1;
                    }
                }
            }
        }
    }
    printf("[atomic_cas] max_val=%d (expect %d)\n", max_val, n - 1);
}

void rc_demo_master_single(void)
{
    printf("[master_single]\n");
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
#pragma omp master
        printf("  MASTER: only thread %d executes this\n", tid);

#pragma omp barrier

#pragma omp single
        {
            printf("  SINGLE: thread %d got the single\n", tid);
        }
    }
}

void rc_demo_barrier(int nthreads)
{
    int phase;
    omp_set_num_threads(nthreads);
    printf("[barrier] %d threads, 3 phases\n", nthreads);
#pragma omp parallel private(phase)
    {
        int tid = omp_get_thread_num();
        for (phase = 0; phase < 3; phase++) {
            printf("  t%d phase%d starts\n", tid, phase);
#pragma omp barrier
            printf("  t%d phase%d done\n", tid, phase);
        }
    }
}

void rc_demo_nowait(int n, int nthreads)
{
    int i;
    omp_set_num_threads(nthreads);
    printf("[nowait] n=%d threads=%d (compare timings)\n", n, nthreads);

    double t1 = omp_get_wtime();
#pragma omp parallel
    {
#pragma omp for nowait
        for (i = 0; i < n; i++) {
            int tid = omp_get_thread_num();
            printf("  for1 i=%d t%d\n", i, tid);
        }
#pragma omp for
        for (i = 0; i < n / 2; i++) {
            int tid = omp_get_thread_num();
            printf("  for2 i=%d t%d\n", i, tid);
        }
    }
    double t2 = omp_get_wtime();
    printf("[nowait] elapsed=%.6f s\n", t2 - t1);
}
