#include "thread_affinity.h"
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

void ta_demo_places(void)
{
    printf("[places] OMP_PLACES=%s\n",
           getenv("OMP_PLACES") ? getenv("OMP_PLACES") : "(not set, using default)");
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int place = omp_get_place_num();
        printf("  tid=%d/%d place=%d\n", tid, nth, place);
    }
}

void ta_demo_proc_bind(void)
{
    printf("[proc_bind] OMP_PROC_BIND=%s\n",
           getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "(not set)");

#pragma omp parallel proc_bind(spread)
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int place = omp_get_place_num();
        printf("  spread : tid=%d/%d place=%d\n", tid, nth, place);
    }

#pragma omp parallel proc_bind(close)
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int place = omp_get_place_num();
        printf("  close  : tid=%d/%d place=%d\n", tid, nth, place);
    }

#pragma omp parallel proc_bind(master)
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int place = omp_get_place_num();
        printf("  master : tid=%d/%d place=%d\n", tid, nth, place);
    }
}

void ta_demo_thread_pinning(void)
{
    printf("[thread_pinning] checking affinity mask per thread\n");
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nprocs = omp_get_num_procs();
        int place = omp_get_place_num();
        int nplaces = omp_get_num_places();
        printf("  tid=%d proc_count=%d place=%d/%d\n",
               tid, nprocs, place, nplaces);
    }
}

void ta_demo_numa_first_touch(int n, int nthreads)
{
    int i;
    double *a = (double *)malloc((size_t)n * sizeof(double));
    omp_set_num_threads(nthreads);
    printf("[numa_first_touch] n=%d threads=%d (first-touch init)\n", n, nthreads);
#pragma omp parallel for
    for (i = 0; i < n; i++) {
        a[i] = 0.0;
    }
    printf("[numa_first_touch] allocation complete\n");
    free(a);
}

void ta_demo_display_env(void)
{
    printf("[display_env] OMP environment:\n");
    printf("  OMP_NUM_THREADS=%s\n",
           getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "default");
    printf("  OMP_PLACES=%s\n",
           getenv("OMP_PLACES") ? getenv("OMP_PLACES") : "default");
    printf("  OMP_PROC_BIND=%s\n",
           getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "default");
    printf("  OMP_DYNAMIC=%s\n",
           getenv("OMP_DYNAMIC") ? getenv("OMP_DYNAMIC") : "default");
    printf("  OMP_NESTED=%s\n",
           getenv("OMP_NESTED") ? getenv("OMP_NESTED") : "default");
    printf("  OMP_SCHEDULE=%s\n",
           getenv("OMP_SCHEDULE") ? getenv("OMP_SCHEDULE") : "default");
    printf("  OMP_MAX_ACTIVE_LEVELS=%s\n",
           getenv("OMP_MAX_ACTIVE_LEVELS") ? getenv("OMP_MAX_ACTIVE_LEVELS") : "default");
    printf("  OMP_WAIT_POLICY=%s\n",
           getenv("OMP_WAIT_POLICY") ? getenv("OMP_WAIT_POLICY") : "default");
    printf("  max_threads=%d num_procs=%d\n",
           omp_get_max_threads(), omp_get_num_procs());
}

void ta_demo_sched_policy(void)
{
    printf("[sched_policy] thread scheduling policy\n");
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        printf("  active thread %d running\n", tid);
    }
}

void ta_demo_nested_affinity(int outer, int inner)
{
    int i;
    omp_set_nested(1);
    printf("[nested_affinity] outer=%d inner=%d\n", outer, inner);
    omp_set_num_threads(outer);
#pragma omp parallel for
    for (i = 0; i < outer; i++) {
        int pid1 = omp_get_place_num();
        omp_set_num_threads(inner);
#pragma omp parallel
        {
            int pid2 = omp_get_place_num();
            printf("  outer_i=%d place_outer=%d place_inner=%d t=%d/%d\n",
                   i, pid1, pid2,
                   omp_get_thread_num(), omp_get_num_threads());
        }
    }
    omp_set_nested(0);
}

void ta_demo_numa_info(void)
{
    printf("[numa_info] NUMA topology overview\n");
    int nprocs = omp_get_num_procs();
    int nplaces = omp_get_num_places();
    int max_threads = omp_get_max_threads();
    printf("  processors=%d places=%d max_threads=%d\n", nprocs, nplaces, max_threads);
    printf("  OMP_PLACES  = %s\n", getenv("OMP_PLACES") ? getenv("OMP_PLACES") : "default");
    printf("  OMP_PROC_BIND = %s\n", getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "default");
}
