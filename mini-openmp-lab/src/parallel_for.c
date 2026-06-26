#include "parallel_for.h"
#include <stdio.h>
#include <omp.h>

void pf_demo_parallel_region(int nthreads)
{
    omp_set_num_threads(nthreads);
    printf("[parallel_region] fork-join with %d threads\n", nthreads);
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        printf("  Thread %d / %d says hello\n", tid, nth);
    }
    printf("[parallel_region] joined\n");
}

void pf_demo_for_static(int n, int chunk)
{
    int i;
    printf("[for_static] n=%d chunk=%d\n", n, chunk);
#pragma omp parallel for schedule(static, chunk)
    for (i = 0; i < n; i++) {
        int tid = omp_get_thread_num();
        printf("  i=%2d -> thread %d\n", i, tid);
    }
}

void pf_demo_for_dynamic(int n, int chunk)
{
    int i;
    printf("[for_dynamic] n=%d chunk=%d\n", n, chunk);
#pragma omp parallel for schedule(dynamic, chunk)
    for (i = 0; i < n; i++) {
        int tid = omp_get_thread_num();
        printf("  i=%2d -> thread %d\n", i, tid);
    }
}

void pf_demo_for_guided(int n, int chunk)
{
    int i;
    printf("[for_guided] n=%d chunk=%d\n", n, chunk);
#pragma omp parallel for schedule(guided, chunk)
    for (i = 0; i < n; i++) {
        int tid = omp_get_thread_num();
        printf("  i=%2d -> thread %d\n", i, tid);
    }
}

void pf_demo_for_auto(int n)
{
    int i;
    printf("[for_auto] n=%d\n", n);
#pragma omp parallel for schedule(auto)
    for (i = 0; i < n; i++) {
        int tid = omp_get_thread_num();
        printf("  i=%2d -> thread %d\n", i, tid);
    }
}

void pf_demo_nested(int outer, int inner)
{
    int i, j;
    int supported = omp_get_nested();
    omp_set_nested(1);
    printf("[nested] outer=%d inner=%d nested_support=%d\n", outer, inner, supported);
#pragma omp parallel for private(j) schedule(static, 1) num_threads(outer)
    for (i = 0; i < outer; i++) {
        int otid = omp_get_thread_num();
#pragma omp parallel for schedule(static, 1) num_threads(inner)
        for (j = 0; j < inner; j++) {
            int itid = omp_get_thread_num();
            printf("  outer=%d(thread %d) inner=%d(thread %d)\n", i, otid, j, itid);
        }
    }
    omp_set_nested(0);
}

void pf_demo_conditional(int n)
{
    int i;
    printf("[conditional] n=%d (parallel if n > 256)\n", n);
#pragma omp parallel for if(n > 256)
    for (i = 0; i < n; i++) {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        printf("  i=%d thread=%d/%d\n", i, tid, nth);
    }
}

void pf_demo_data_scope(int n)
{
    int i;
    int shared_val = 100;
    int first_val = 200;
    int last_val;
    printf("[data_scope] n=%d\n", n);
#pragma omp parallel for shared(shared_val) \
    firstprivate(first_val) lastprivate(last_val) private(i)
    for (i = 0; i < n; i++) {
        first_val += i;
        last_val = first_val;
        printf("  [%d] shared=%d first=%d last=%d\n", i, shared_val, first_val, last_val);
    }
    printf("[data_scope] after: last_val=%d (should be from last iteration)\n", last_val);
}

void pf_demo_reduction_loop(int n)
{
    int i;
    double sum = 0.0;
    int max_val = -1;
    printf("[reduction_loop] n=%d\n", n);
#pragma omp parallel for reduction(+:sum) reduction(max:max_val) private(i)
    for (i = 0; i < n; i++) {
        sum += (double)(i * i);
        if (i > max_val) max_val = i;
    }
    printf("[reduction_loop] sum(i^2) = %.0f, max = %d\n", sum, max_val);
}

void pf_demo_collapse(int n)
{
    int i, j;
    printf("[collapse] n=%d (collapse(2) on 2D loop)\n", n);
#pragma omp parallel for collapse(2) private(i, j)
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            int tid = omp_get_thread_num();
            printf("  (%d,%d) -> t%d\n", i, j, tid);
        }
    }
}

void pf_demo_section(void)
{
    printf("[section] parallel sections example\n");
#pragma omp parallel sections
    {
#pragma omp section
        {
            printf("  section A: compute array sum\n");
        }
#pragma omp section
        {
            printf("  section B: compute matrix multiply\n");
        }
#pragma omp section
        {
            printf("  section C: compute sort\n");
        }
    }
}
