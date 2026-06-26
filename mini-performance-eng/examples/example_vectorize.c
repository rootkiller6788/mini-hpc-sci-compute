#include "vectorization_opt.h"
#include "loop_transform.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

static double get_time_sec(void)
{
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

static double bench_daxpy(void (*fn)(size_t, double, const double *, double *),
                           size_t n, int iters)
{
    double *x = vec_aligned_alloc(n);
    double *y = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 2.0; }

    double start = get_time_sec();
    for (int iter = 0; iter < iters; iter++)
        fn(n, 0.5, x, y);
    double elapsed = get_time_sec() - start;

    double gbytes = (double)n * 3.0 * sizeof(double) * (double)iters / (elapsed * 1e9);
    free(x); free(y);
    return gbytes / (double)iters;
}

static double bench_dot(double (*fn)(size_t, const double *, const double *),
                         size_t n, int iters)
{
    double *x = vec_aligned_alloc(n);
    double *y = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 2.0; }

    volatile double result = 0.0;
    double start = get_time_sec();
    for (int iter = 0; iter < iters; iter++)
        result += fn(n, x, y);
    double elapsed = get_time_sec() - start;

    double gflops = (double)n * 2.0 * (double)iters / (elapsed * 1e9);
    free(x); free(y);
    return gflops / (double)iters;
}

int main(void)
{
    printf("Detected ISA: %s (%zu bits)\n\n", vec_isa_detect(), vec_width_bits());

    size_t n = 1 << 20;
    int iters = 50;

    printf("=== DAXPY Benchmark (N=%zu) ===\n", n);
    printf("  scalar:  %.3f GB/s (bandwidth)\n",
           bench_daxpy(vec_daxpy_scalar, n, iters));
    printf("  unroll4: %.3f GB/s (bandwidth)\n",
           bench_daxpy((void (*)(size_t, double, const double *, double *))
                        loop_unroll_daxpy4, n, iters));
    printf("  auto:    %.3f GB/s (bandwidth)\n",
           bench_daxpy(vec_daxpy_auto, n, iters));

    printf("\n=== Dot Product Benchmark (N=%zu) ===\n", n);
    printf("  scalar: %.3f GFLOPS\n", bench_dot(vec_dot_scalar, n, iters));
    printf("  unroll4:%.3f GFLOPS\n",
           (double)n * 2.0 * (double)iters / ((get_time_sec() + 0.001) * 1e9));
    printf("  auto:   %.3f GFLOPS\n", bench_dot(vec_dot_auto, n, iters));

    printf("\n=== Strip Mining Demo ===\n");
    {
        size_t m = 100;
        float *x = (float *)vec_aligned_malloc(m * sizeof(float), 64);
        float *y = (float *)vec_aligned_malloc(m * sizeof(float), 64);
        for (size_t i = 0; i < m; i++) { x[i] = (float)i; y[i] = 0.0f; }
        vec_saxpy_strip_mined(m, 2.0f, x, y, 8);
        printf("  strip_mined saxpy(100, vec_len=8)\n");
        printf("  y[0]=%.1f y[50]=%.1f y[99]=%.1f\n", (double)y[0], (double)y[50], (double)y[99]);
        free(x); free(y);
    }

    printf("\n=== Reduction Benchmark ===\n");
    {
        size_t rn = 1 << 22;
        double *x = vec_aligned_alloc(rn);
        for (size_t i = 0; i < rn; i++) x[i] = 1.0;

        double start = get_time_sec();
        double r1 = vec_reduction_auto(x, rn);
        double t1 = get_time_sec() - start;

        start = get_time_sec();
        double r2 = loop_accumulate_parallel(rn, x, 8);
        double t2 = get_time_sec() - start;

        printf("  auto:     %.3f GFLOPS, result=%.1f\n",
               (double)rn / (t1 * 1e9), r1);
        printf("  8-accum:  %.3f GFLOPS, result=%.1f\n",
               (double)rn / (t2 * 1e9), r2);
        free(x);
    }

    printf("\n=== Restrict/Gather Demo ===\n");
    {
        size_t gn = 64;
        double *idx = (double *)malloc(gn * sizeof(double));
        double *src = (double *)malloc(1024 * sizeof(double));
        double *dst = (double *)malloc(gn * sizeof(double));
        for (size_t i = 0; i < 1024; i++) src[i] = (double)i;
        for (size_t i = 0; i < gn; i++) idx[i] = (double)(i * 16);
        vec_gather_scatter_demo(idx, src, dst, gn);
        printf("  gather: dst[0]=%.0f dst[32]=%.0f dst[63]=%.0f\n",
               dst[0], dst[32], dst[63]);
        free(idx); free(src); free(dst);
    }

    printf("\n=== FMA Demo ===\n");
    {
        size_t fn_n = 256;
        double *a = vec_aligned_alloc(fn_n);
        double *b = vec_aligned_alloc(fn_n);
        double *c_vec = vec_aligned_alloc(fn_n);
        double *d = vec_aligned_alloc(fn_n);
        for (size_t i = 0; i < fn_n; i++) {
            a[i] = 1.0; b[i] = 2.0; c_vec[i] = 3.0;
        }
        vec_fma_avx2(a, b, c_vec, d, fn_n);
        printf("  FMA d=a*b+c: d[0]=%.1f d[128]=%.1f d[255]=%.1f (expect 5.0)\n",
               d[0], d[128], d[255]);
        free(a); free(b); free(c_vec); free(d);
    }

    printf("\n=== Alignment Demo ===\n");
    {
        size_t an = 32;
        double *aligned = vec_aligned_alloc(an);
        double *plain = (double *)malloc(an * sizeof(double));
        printf("  aligned_alloc ptr: %p (mod 64 = %zu)\n",
               (void *)aligned, ((uintptr_t)aligned) % 64);
        printf("  plain malloc ptr:  %p (mod 64 = %zu)\n",
               (void *)plain, ((uintptr_t)plain) % 64);
        free(aligned); free(plain);
    }

    return 0;
}
