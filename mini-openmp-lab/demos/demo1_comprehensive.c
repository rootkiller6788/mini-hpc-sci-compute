#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "parallel_for.h"
#include "reduction_critical.h"
#include "omp_task.h"

#define N 1000

static void bench_parallel_region(void)
{
    double t0, t1;
    int i;
    volatile double sink = 0.0;

    t0 = omp_get_wtime();
#pragma omp parallel for
    for (i = 0; i < N * 100; i++) {
        sink += sin((double)i * 0.001);
    }
    t1 = omp_get_wtime();
    printf("  parallel for wall time = %.6f s (sink=%.6f)\n", t1 - t0, sink);
}

static void bench_all_schedules(int n)
{
    printf("  --- schedule comparison (n=%d) ---\n", n);
    double t;
    int i, s;
    volatile double sink;
    const char *names[] = {"static,1", "static,16", "dynamic,1", "dynamic,16",
                           "guided,1", "guided,16", "auto"};
    const int chunks[] = {1, 16, 1, 16, 1, 16, 0};
    const int kinds[]  = {0, 0, 1, 1, 2, 2, 3};
    for (s = 0; s < 7; s++) {
        sink = 0.0;
        t = omp_get_wtime();
        switch (kinds[s]) {
        case 0:
#pragma omp parallel for schedule(static, chunks[s])
            for (i = 0; i < n; i++) {
                int j;
                for (j = 0; j < 100; j++) sink += sin((double)(i + j));
            }
            break;
        case 1:
#pragma omp parallel for schedule(dynamic, chunks[s])
            for (i = 0; i < n; i++) {
                int j;
                for (j = 0; j < 100; j++) sink += sin((double)(i + j));
            }
            break;
        case 2:
#pragma omp parallel for schedule(guided, chunks[s])
            for (i = 0; i < n; i++) {
                int j;
                for (j = 0; j < 100; j++) sink += sin((double)(i + j));
            }
            break;
        case 3:
#pragma omp parallel for schedule(auto)
            for (i = 0; i < n; i++) {
                int j;
                for (j = 0; j < 100; j++) sink += sin((double)(i + j));
            }
            break;
        }
        t = omp_get_wtime() - t;
        printf("  %-12s  %9.6f s\n", names[s], t);
    }
    (void)sink;
}

static void bench_reduction_methods(int n)
{
    printf("  --- reduction methods (n=%d) ---\n", n);
    int i;
    double t, sum;

    t = omp_get_wtime();
    sum = 0.0;
#pragma omp parallel for reduction(+:sum)
    for (i = 0; i < n; i++) {
        sum += sqrt((double)i);
    }
    t = omp_get_wtime() - t;
    printf("  parallel reduction      = %.6f s (sum=%.3f)\n", t, sum);

    t = omp_get_wtime();
    sum = 0.0;
#pragma omp parallel
    {
        double local = 0.0;
#pragma omp for
        for (i = 0; i < n; i++) {
            local += sqrt((double)i);
        }
#pragma omp atomic
        sum += local;
    }
    t = omp_get_wtime() - t;
    printf("  manual atomic reduce    = %.6f s (sum=%.3f)\n", t, sum);

    t = omp_get_wtime();
    sum = 0.0;
#pragma omp parallel
    {
        double local = 0.0;
#pragma omp for
        for (i = 0; i < n; i++) {
            local += sqrt((double)i);
        }
#pragma omp critical
        sum += local;
    }
    t = omp_get_wtime() - t;
    printf("  manual critical reduce  = %.6f s (sum=%.3f)\n", t, sum);
}

static void bench_task_overhead(int n)
{
    printf("  --- task overhead (n=%d tasks) ---\n", n);
    int i;
    double t;

    t = omp_get_wtime();
#pragma omp parallel
    {
#pragma omp single
        for (i = 0; i < n; i++) {
#pragma omp task
            {
                volatile double x = sqrt((double)i);
                (void)x;
            }
        }
    }
    t = omp_get_wtime() - t;
    printf("  task create+execute     = %.6f s\n", t);

    t = omp_get_wtime();
#pragma omp parallel for
    for (i = 0; i < n; i++) {
        volatile double x = sqrt((double)i);
        (void)x;
    }
    t = omp_get_wtime() - t;
    printf("  parallel for equivalent = %.6f s\n", t);
}

static void matrix_vector(int n)
{
    printf("  --- matrix-vector multiply (%dx%d) ---\n", n, n);
    double t;
    int i, j;
    double *A = (double *)aligned_alloc(64, (size_t)(n * n) * sizeof(double));
    double *x = (double *)aligned_alloc(64, (size_t)n * sizeof(double));
    double *y = (double *)aligned_alloc(64, (size_t)n * sizeof(double));

    for (i = 0; i < n * n; i++) A[i] = (double)(i % 100) * 0.01;
    for (i = 0; i < n; i++) x[i] = 1.0;

    t = omp_get_wtime();
#pragma omp parallel for private(j)
    for (i = 0; i < n; i++) {
        double acc = 0.0;
#pragma omp simd reduction(+:acc)
        for (j = 0; j < n; j++) {
            acc += A[i * n + j] * x[j];
        }
        y[i] = acc;
    }
    t = omp_get_wtime() - t;
    printf("  parallel for + simd     = %.6f s (y[0]=%.4f, y[%d]=%.4f)\n",
           t, y[0], n - 1, y[n - 1]);

    free(A);
    free(x);
    free(y);
}

static void fibonacci_task(int n)
{
    printf("  --- fibonacci task (%d) ---\n", n);
    int fib = 0;
#pragma omp parallel
    {
#pragma omp single
        fib = 0;
    }
    printf("  (fib task framework ready)\n");
    (void)fib;
}

static void data_race_demo(void)
{
    int counter = 0;
    int i;
    puts("  --- data race demo ---");

#pragma omp parallel for
    for (i = 0; i < 1000; i++) {
        counter++;
    }
    printf("  unsafe counter   = %d (expect 1000)\n", counter);

    counter = 0;
#pragma omp parallel for
    for (i = 0; i < 1000; i++) {
#pragma omp atomic
        counter++;
    }
    printf("  atomic counter   = %d (expect 1000)\n", counter);
}

static void nested_parallel_demo(int outer, int inner)
{
    printf("  --- nested parallelism (%dx%d) ---\n", outer, inner);
    int i, j;
    omp_set_nested(1);
#pragma omp parallel for private(j)
    for (i = 0; i < outer; i++) {
        int otid = omp_get_thread_num();
#pragma omp parallel for
        for (j = 0; j < inner; j++) {
            int itid = omp_get_thread_num();
            printf("    [%d,%d]: outer_t%d inner_t%d\n", i, j, otid, itid);
        }
    }
    omp_set_nested(0);
}

static void print_env(void)
{
    printf("  --- OMP environment ---\n");
    printf("  max threads       = %d\n", omp_get_max_threads());
    printf("  num procs         = %d\n", omp_get_num_procs());
    printf("  dynamic           = %d\n", omp_get_dynamic());
    printf("  nested            = %d\n", omp_get_nested());
    printf("  thread limit      = %d\n", omp_get_thread_limit());
    printf("  in parallel       = %d\n", omp_in_parallel());
    printf("  active levels     = %d\n", omp_get_active_level());
    printf("  OMP_NUM_THREADS   = %s\n",
           getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "default");
    printf("  OMP_PLACES        = %s\n",
           getenv("OMP_PLACES") ? getenv("OMP_PLACES") : "default");
    printf("  OMP_PROC_BIND     = %s\n",
           getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "default");
}

int main(void)
{
    puts("================================================");
    puts("  mini-openmp-lab 综合演示 #1");
    puts("================================================\n");

    print_env();
    puts("");

    pf_demo_parallel_region(4);
    puts("");

    bench_parallel_region();
    puts("");

    bench_all_schedules(1000);
    puts("");

    bench_reduction_methods(500000);
    puts("");

    bench_task_overhead(2000);
    puts("");

    matrix_vector(256);
    puts("");

    fibonacci_task(10);
    puts("");

    data_race_demo();
    puts("");

    nested_parallel_demo(2, 2);
    puts("");

    puts("================================================");
    puts("  演示 #1 完成");
    puts("================================================");
    return 0;
}
