#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "simd_vector.h"
#include "thread_affinity.h"
#include "omp_task.h"

#define SIZE (1 << 20)

static void saxpy_bench(int n)
{
    printf("--- SAXPY benchmark (n=%d) ---\n", n);
    int i;
    float a = 2.5f;
    float *x = (float *)malloc((size_t)n * sizeof(float));
    float *y = (float *)malloc((size_t)n * sizeof(float));
    double t;

    for (i = 0; i < n; i++) { x[i] = (float)i; y[i] = (float)(n - i); }

    t = omp_get_wtime();
#pragma omp parallel for simd
    for (i = 0; i < n; i++) {
        y[i] = a * x[i] + y[i];
    }
    t = omp_get_wtime() - t;
    printf("  omp parallel for simd   = %.6f s   y[%d]=%.3f\n", t, n - 1, y[n - 1]);

    for (i = 0; i < n; i++) y[i] = (float)(n - i);

    t = omp_get_wtime();
#pragma omp parallel for
    for (i = 0; i < n; i++) {
        y[i] = a * x[i] + y[i];
    }
    t = omp_get_wtime() - t;
    printf("  omp parallel for (only) = %.6f s   y[%d]=%.3f\n", t, n - 1, y[n - 1]);

    for (i = 0; i < n; i++) y[i] = (float)(n - i);

    t = omp_get_wtime();
    for (i = 0; i < n; i++) {
        y[i] = a * x[i] + y[i];
    }
    t = omp_get_wtime() - t;
    printf("  serial                  = %.6f s   y[%d]=%.3f\n", t, n - 1, y[n - 1]);

    free(x);
    free(y);
}

static void pi_monte_carlo(long long samples)
{
    printf("--- Monte Carlo pi (samples=%lld) ---\n", samples);
    long long i, count = 0;
    double t, pi;

    t = omp_get_wtime();
#pragma omp parallel
    {
        unsigned int seed = (unsigned int)(omp_get_thread_num() * 123456789u + 1u);
#pragma omp for reduction(+:count)
        for (i = 0; i < samples; i++) {
            seed = seed * 1103515245u + 12345u;
            double x = (double)(seed & 0x7FFFFFFFu) / (double)0x7FFFFFFFu;
            seed = seed * 1103515245u + 12345u;
            double y = (double)(seed & 0x7FFFFFFFu) / (double)0x7FFFFFFFu;
            if (x * x + y * y <= 1.0) count++;
        }
    }
    pi = 4.0 * (double)count / (double)samples;
    t = omp_get_wtime() - t;
    printf("  pi  = %.10f\n", pi);
    printf("  err = %+.2e\n", pi - 3.14159265358979323846);
    printf("  time = %.6f s\n", t);
}

static void pipeline_task(int stages)
{
    printf("--- task pipeline (%d stages) ---\n", stages);
    int data = 0;
    double t;

    t = omp_get_wtime();
#pragma omp parallel
    {
#pragma omp single
        {
            int s;
#pragma omp task depend(out: data)
            {
                printf("  [stage 0] produce: data = 1\n");
                data = 1;
            }
            for (s = 1; s < stages; s++) {
#pragma omp task depend(inout: data)
                {
                    printf("  [stage %d] process: data %d -> %d\n", s, data, data * 2);
                    data *= 2;
                }
            }
#pragma omp task depend(in: data)
            {
                printf("  [stage %d] consume: final data = %d\n", stages, data);
            }
        }
    }
    t = omp_get_wtime() - t;
    printf("  pipeline time = %.6f s\n", t);
}

static void mandelbrot_task(int w, int h, int max_iter)
{
    printf("--- Mandelbrot with taskloop (w=%d h=%d iter=%d) ---\n", w, h, max_iter);
    int *image = (int *)calloc((size_t)(w * h), sizeof(int));
    double t;
    int row;

    t = omp_get_wtime();
#pragma omp parallel
    {
#pragma omp single
        {
#pragma omp taskloop grainsize(1)
            for (row = 0; row < h; row++) {
                int col;
                for (col = 0; col < w; col++) {
                    double x0 = ((double)col / w) * 3.5 - 2.5;
                    double y0 = ((double)row / h) * 2.0 - 1.0;
                    double x = 0.0, y = 0.0;
                    int iter = 0;
                    while (x * x + y * y <= 4.0 && iter < max_iter) {
                        double xt = x * x - y * y + x0;
                        y = 2.0 * x * y + y0;
                        x = xt;
                        iter++;
                    }
                    image[row * w + col] = iter;
                }
            }
        }
    }
    t = omp_get_wtime() - t;
    printf("  mandelbrot time = %.3f s\n", t);
    printf("  image[0]=%d image[%d]=%d\n",
           image[0], w * h - 1, image[w * h - 1]);

    free(image);
}

static void stencil_2d(int n)
{
    printf("--- 2D stencil (Jacobi, %dx%d) ---\n", n, n);
    int i, j, k, iterations = 100;
    double t;
    double *u = (double *)malloc((size_t)(n * n) * sizeof(double));
    double *v = (double *)malloc((size_t)(n * n) * sizeof(double));

    for (i = 0; i < n * n; i++) u[i] = 1.0;

    t = omp_get_wtime();
    for (k = 0; k < iterations; k++) {
#pragma omp parallel for private(j) collapse(2)
        for (i = 1; i < n - 1; i++) {
            for (j = 1; j < n - 1; j++) {
                v[i * n + j] = 0.25 * (u[(i - 1) * n + j] + u[(i + 1) * n + j] +
                                        u[i * n + j - 1] + u[i * n + j + 1]);
            }
        }
#pragma omp parallel for private(j) collapse(2)
        for (i = 1; i < n - 1; i++) {
            for (j = 1; j < n - 1; j++) {
                u[i * n + j] = v[i * n + j];
            }
        }
    }
    t = omp_get_wtime() - t;
    printf("  100 iterations = %.6f s (u[%d]=%.6f)\n",
           t, n * n / 2, u[n * n / 2]);

    free(u);
    free(v);
}

static void quicksort_task(int *a, int lo, int hi, int cutoff)
{
    if (hi - lo < cutoff) {
        int i, j;
        for (i = lo + 1; i <= hi; i++) {
            int key = a[i];
            for (j = i - 1; j >= lo && a[j] > key; j--) {
                a[j + 1] = a[j];
            }
            a[j + 1] = key;
        }
        return;
    }

    int pivot = a[hi];
    int i = lo - 1;
    int j, tmp;
    for (j = lo; j < hi; j++) {
        if (a[j] <= pivot) {
            i++;
            tmp = a[i]; a[i] = a[j]; a[j] = tmp;
        }
    }
    tmp = a[i + 1]; a[i + 1] = a[hi]; a[hi] = tmp;
    int p = i + 1;

#pragma omp task shared(a) firstprivate(lo, p, cutoff) if((p - lo) > cutoff)
    quicksort_task(a, lo, p - 1, cutoff);
#pragma omp task shared(a) firstprivate(p, hi, cutoff) if((hi - p) > cutoff)
    quicksort_task(a, p + 1, hi, cutoff);
}

static void parallel_quicksort_demo(void)
{
    int n = 500000;
    int cutoff = 1000;
    int *a = (int *)malloc((size_t)n * sizeof(int));
    int i;
    double t;

    for (i = 0; i < n; i++) a[i] = rand() % n;

    printf("--- Parallel quick sort (n=%d cutoff=%d) ---\n", n, cutoff);
    t = omp_get_wtime();
#pragma omp parallel
    {
#pragma omp single
        quicksort_task(a, 0, n - 1, cutoff);
    }
    t = omp_get_wtime() - t;

    int sorted = 1;
    for (i = 1; i < n; i++)
        if (a[i] < a[i - 1]) { sorted = 0; break; }
    printf("  time = %.3f s, sorted = %d\n", t, sorted);

    free(a);
}

static void section_demo(void)
{
    printf("--- sections demo ---\n");
#pragma omp parallel sections
    {
#pragma omp section
        {
            printf("  section 1: compute sum of squares\n");
            int i;
            long long s = 0;
            for (i = 0; i < 1000; i++) s += (long long)i * i;
            printf("  section 1: result = %lld\n", s);
        }
#pragma omp section
        {
            printf("  section 2: compute factorial\n");
            int i;
            long long f = 1;
            for (i = 1; i <= 20; i++) f *= i;
            printf("  section 2: result = %lld\n", f);
        }
#pragma omp section
        {
            printf("  section 3: compute fibonacci\n");
            long long a = 0, b = 1;
            int i;
            for (i = 0; i < 50; i++) {
                long long t = a + b;
                a = b;
                b = t;
            }
            printf("  section 3: F50 = %lld\n", a);
        }
    }
}

static void flush_demo(void)
{
    printf("--- flush demo ---\n");
    int flag = 0;
    int data = 0;
#pragma omp parallel num_threads(2)
    {
        int tid = omp_get_thread_num();
        if (tid == 0) {
            data = 42;
#pragma omp flush(data, flag)
            flag = 1;
#pragma omp flush(flag)
            printf("  t0: produced data=%d, set flag=%d\n", data, flag);
        } else {
            int seen = 0;
            while (!seen) {
#pragma omp flush(flag)
                seen = flag;
            }
#pragma omp flush(data)
            printf("  t1: consumed data=%d after seeing flag=%d\n", data, seen);
        }
    }
}

static void thread_private_demo(void)
{
    printf("--- threadprivate demo ---\n");
    static int tls_counter;
#pragma omp threadprivate(tls_counter)

#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        tls_counter = tid * 10;
        printf("  t%d init tls_counter=%d\n", tid, tls_counter);
    }

#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        tls_counter += 1;
        printf("  t%d tls_counter=%d\n", tid, tls_counter);
    }
}

static void copyin_demo(void)
{
    printf("--- copyin demo ---\n");
    static int shared_data = 999;
#pragma omp threadprivate(shared_data)

    printf("  master: shared_data = %d\n", shared_data);

#pragma omp parallel copyin(shared_data)
    {
        int tid = omp_get_thread_num();
        printf("  t%d: shared_data = %d\n", tid, shared_data);
    }
}

int main(void)
{
    puts("================================================");
    puts("  mini-openmp-lab 综合演示 #2");
    puts("================================================\n");

    puts("= SIMD & Vectorization =");
    sv_demo_simd_basic(16);
    sv_demo_simd_reduction(1000);
    sv_demo_simd_aligned(32);
    sv_demo_simd_safelen(16);
    sv_demo_gather_scatter(8);
    sv_demo_divergence(40);
    sv_demo_auto_vectorize(SIZE);
    puts("");

    puts("= Thread Affinity =");
    ta_demo_places();
    ta_demo_proc_bind();
    ta_demo_thread_pinning();
    ta_demo_display_env();
    ta_demo_nested_affinity(2, 2);
    puts("");

    puts("= Performance Benchmarks =");
    saxpy_bench(SIZE);
    puts("");

    pi_monte_carlo(5000000LL);
    puts("");

    puts("= Task Parallel Patterns =");
    pipeline_task(5);
    puts("");

    mandelbrot_task(160, 40, 256);
    puts("");

    parallel_quicksort_demo();
    puts("");

    puts("= Stencil Computation =");
    stencil_2d(256);
    puts("");

    puts("= Worksharing & Synchronization =");
    section_demo();
    puts("");

    flush_demo();
    puts("");

    thread_private_demo();
    puts("");

    copyin_demo();
    puts("");

    puts("================================================");
    puts("  演示 #2 完成");
    puts("================================================");
    return 0;
}
