#include "roofline_model.h"
#include "cache_blocking.h"
#include "vectorization_opt.h"
#include "loop_transform.h"
#include "memory_prefetch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#define UNUSED(x) (void)(x)

static double get_time(void)
{
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

static double bench_daxpy_gbytes(size_t n, int iters)
{
    double *x = vec_aligned_alloc(n);
    double *y = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 2.0; }

    double start = get_time();
    for (int iter = 0; iter < iters; iter++)
        vec_daxpy_auto(n, 0.5, x, y);
    double elapsed = get_time() - start;

    double bytes = (double)n * 3.0 * sizeof(double) * (double)iters;
    double gbytes = bytes / (elapsed * 1e9);
    free(x); free(y);
    return gbytes;
}

static double bench_daxpy_scalar_gbytes(size_t n, int iters)
{
    double *x = vec_aligned_alloc(n);
    double *y = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 2.0; }

    double start = get_time();
    for (int iter = 0; iter < iters; iter++)
        vec_daxpy_scalar(n, 0.5, x, y);
    double elapsed = get_time() - start;

    double bytes = (double)n * 3.0 * sizeof(double) * (double)iters;
    double gbytes = bytes / (elapsed * 1e9);
    free(x); free(y);
    return gbytes;
}

static double bench_dot_gflops(size_t n, int iters)
{
    double *x = vec_aligned_alloc(n);
    double *y = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 1.0; }

    volatile double result = 0.0;
    double start = get_time();
    for (int iter = 0; iter < iters; iter++)
        result += vec_dot_auto(n, x, y);
    double elapsed = get_time() - start;

    double flops = (double)n * 2.0 * (double)iters;
    double gflops = flops / (elapsed * 1e9);
    free(x); free(y);
    return gflops;
}

static double bench_dot_scalar_gflops(size_t n, int iters)
{
    double *x = vec_aligned_alloc(n);
    double *y = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 1.0; }

    volatile double result = 0.0;
    double start = get_time();
    for (int iter = 0; iter < iters; iter++)
        result += vec_dot_scalar(n, x, y);
    double elapsed = get_time() - start;

    double flops = (double)n * 2.0 * (double)iters;
    double gflops = flops / (elapsed * 1e9);
    free(x); free(y);
    return gflops;
}

static double bench_unroll_dot_gflops(size_t n, int iters)
{
    double *x = vec_aligned_alloc(n);
    double *y = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 1.0; }

    double result = 0.0;
    double start = get_time();
    for (int iter = 0; iter < iters; iter++) {
        double r;
        loop_unroll_dot8(n, x, y, &r);
        result += r;
    }
    double elapsed = get_time() - start;

    double flops = (double)n * 2.0 * (double)iters;
    double gflops = flops / (elapsed * 1e9);
    free(x); free(y);
    UNUSED(result);
    return gflops;
}

#define ROOFLINE_BENCH_AI(name_str, flops_val, bytes_val, gflops_val) \
    do { \
        double ai = (double)(flops_val) / (double)(bytes_val); \
        roofline_kernel_t kernel; \
        roofline_analyze_kernel(&kernel, &model, ai, (gflops_val)); \
        printf("%-24s %-10.2f %-12.1f %-16s %s\n", \
               name_str, ai, (gflops_val), roofline_bound_string(kernel.bound), \
               roofline_opt_strategy(kernel.bound)); \
    } while (0)

int main(void)
{
    printf("=======================================================\n");
    printf("  mini-performance-eng: Roofline Analysis Demo\n");
    printf("=======================================================\n\n");

    /* --- SECTION 1: Roofline Models --- */
    printf("--- Roofline Models ---\n\n");

    roofline_model_t a100_model, h100_model, zen4_model, skylake_model;
    roofline_init(&a100_model, ROOFLINE_ARCH_GPU_A100);
    roofline_init(&h100_model, ROOFLINE_ARCH_GPU_H100);
    roofline_init(&zen4_model, ROOFLINE_ARCH_CPU_ZEN4);
    roofline_init(&skylake_model, ROOFLINE_ARCH_CPU_SKYLAKE);

    roofline_add_cache_level(&a100_model, 19000.0, "L1");
    roofline_add_cache_level(&a100_model, 4000.0, "L2");

    roofline_print_model(&a100_model);
    printf("\n");
    roofline_print_model(&h100_model);
    printf("\n");
    roofline_print_model(&zen4_model);
    printf("\n");

    /* --- SECTION 2: Kernel Classification --- */
    printf("\n--- Kernel Classification (A100) ---\n\n");

    roofline_model_t model;
    roofline_init(&model, ROOFLINE_ARCH_GPU_A100);
    roofline_add_cache_level(&model, 19000.0, "L1");
    roofline_add_cache_level(&model, 4000.0, "L2");

    printf("%-24s %-10s %-12s %-16s %s\n",
           "Kernel", "AI", "GFLOPS", "Bound", "Strategy");

    /* Memory-bound: low AI */
    ROOFLINE_BENCH_AI("Memory (AI=0.01)", 1, 100, 50.0);
    ROOFLINE_BENCH_AI("Memory (AI=0.02)", 1, 50, 200.0);
    ROOFLINE_BENCH_AI("Memory (AI=0.05)", 1, 20, 500.0);

    /* Near ridge */
    ROOFLINE_BENCH_AI("Near Ridge #1", 1, 8, 10000.0);
    ROOFLINE_BENCH_AI("Near Ridge #2", 1, 6, 15000.0);

    /* Compute-bound: high AI */
    ROOFLINE_BENCH_AI("Compute (AI=1)", 1, 1, 18000.0);
    ROOFLINE_BENCH_AI("Compute (peak)", 1, 1, 19500.0);

    /* --- SECTION 3: ISA Detection --- */
    printf("\n--- ISA & Vectorization ---\n\n");
    printf("Detected ISA:   %s\n", vec_isa_detect());
    printf("Vector Width:   %zu bits (%zu bytes)\n",
           vec_width_bits(), vec_width_bits() / 8);
#if defined(__AVX512F__)
    printf("Double / vec:   %d\n", 8);
#elif defined(__AVX__)
    printf("Double / vec:   %d\n", 4);
#elif defined(__ARM_NEON)
    printf("Double / vec:   %d\n", 2);
#else
    printf("Double / vec:   %d (scalar)\n", 1);
#endif

    /* --- SECTION 4: DAXPY Bandwidth Benchmark --- */
    printf("\n--- DAXPY Bandwidth ---\n\n");

    size_t daxpy_n = 1 << 22;
    int daxpy_iters = 200;

    printf("Problem size: %zu elements (%.1f MB per array)\n",
           daxpy_n, (double)daxpy_n * sizeof(double) / (1024.0 * 1024.0));

    double bw_scalar = bench_daxpy_scalar_gbytes(daxpy_n, daxpy_iters);
    double bw_auto = bench_daxpy_gbytes(daxpy_n, daxpy_iters);
    double bw_unroll4, bw_unroll8;
    {
        double *x = vec_aligned_alloc(daxpy_n);
        double *y = vec_aligned_alloc(daxpy_n);
        for (size_t i = 0; i < daxpy_n; i++) { x[i] = 1.0; y[i] = 2.0; }
        double start = get_time();
        for (int iter = 0; iter < daxpy_iters; iter++)
            loop_unroll_daxpy4(daxpy_n, 0.5, x, y);
        double elapsed = get_time() - start;
        double bytes = (double)daxpy_n * 3.0 * sizeof(double) * (double)daxpy_iters;
        bw_unroll4 = bytes / (elapsed * 1e9);
        start = get_time();
        for (int iter = 0; iter < daxpy_iters; iter++)
            loop_unroll_daxpy8(daxpy_n, 0.5, x, y);
        elapsed = get_time() - start;
        bw_unroll8 = bytes / (elapsed * 1e9);
        free(x); free(y);
    }

    printf("  scalar:   %.3f GB/s\n", bw_scalar);
    printf("  unroll4:  %.3f GB/s\n", bw_unroll4);
    printf("  unroll8:  %.3f GB/s\n", bw_unroll8);
    printf("  SIMD:     %.3f GB/s\n", bw_auto);

    /* --- SECTION 5: Dot Product --- */
    printf("\n--- Dot Product GFLOPS ---\n\n");

    size_t dot_n = 1 << 22;
    int dot_iters = 200;

    double dot_scalar = bench_dot_scalar_gflops(dot_n, dot_iters);
    double dot_unroll = bench_unroll_dot_gflops(dot_n, dot_iters);
    double dot_simd = bench_dot_gflops(dot_n, dot_iters);

    printf("  scalar:   %.3f GFLOPS\n", dot_scalar);
    printf("  unroll8:  %.3f GFLOPS\n", dot_unroll);
    printf("  SIMD:     %.3f GFLOPS\n", dot_simd);

    /* --- SECTION 6: Prefetch Configuration --- */
    printf("\n--- Prefetch Calibration ---\n\n");

    prefetch_params_t prefetch;
    prefetch_params_init(&prefetch, 4.0, 80.0, 64);
    printf("CPU Frequency:     %.1f GHz\n", 4.0);
    printf("Memory Latency:    %.0f ns\n", prefetch.mem_latency_ns);
    printf("Bytes/Cycle:       %.1f B/cycle\n", prefetch.bytes_per_cycle);
    printf("Cache Line:        %zu B\n", prefetch.cache_line_size);
    printf("Prefetch Distance: %zu lines\n", prefetch.prefetch_distance_lines);

    /* --- SECTION 7: Streaming Prefetch Benchmark --- */
    printf("\n--- Stream Prefetch (N=%zu) ---\n\n", daxpy_n);

    {
        double *src = vec_aligned_alloc(daxpy_n);
        double *dst = vec_aligned_alloc(daxpy_n);
        for (size_t i = 0; i < daxpy_n; i++) src[i] = (double)i;

        double start = get_time();
        for (int iter = 0; iter < daxpy_iters; iter++)
            prefetch_stream_read(src, dst, daxpy_n, 8);
        double t_prefetch = get_time() - start;

        memset(dst, 0, daxpy_n * sizeof(double));
        start = get_time();
        for (int iter = 0; iter < daxpy_iters; iter++)
            prefetch_stream_read(src, dst, daxpy_n, 0);
        double t_noprefetch = get_time() - start;
        UNUSED(t_noprefetch);

        double bytes = (double)daxpy_n * sizeof(double) * 2.0 * (double)daxpy_iters;
        printf("  prefetch(dist=8):    %.3f GB/s (%.4f sec)\n",
               bytes / (t_prefetch * 1e9), t_prefetch);

        free(src); free(dst);
    }

    /* --- SECTION 8: Loop Transform Showcase --- */
    printf("\n--- Loop Transform Showcase ---\n\n");

    /* Loop fusion */
    {
        size_t nf = 1000;
        double *a = (double *)malloc(nf * sizeof(double));
        double *b = (double *)malloc(nf * sizeof(double));
        double *c = (double *)malloc(nf * sizeof(double));
        double *d = (double *)malloc(nf * sizeof(double));
        for (size_t i = 0; i < nf; i++) { a[i] = i * 1.0; b[i] = i * 2.0; }

        loop_fusion_demo(a, b, c, d, nf);
        printf("  loop_fusion:       c[N]=%.0f, d[N]=%.0f (fused pass)\n", c[nf - 1], d[nf - 1]);

        free(a); free(b); free(c); free(d);
    }

    /* Loop unswitching */
    {
        size_t nu = 100;
        double *x = (double *)malloc(nu * sizeof(double));
        double *y1 = (double *)malloc(nu * sizeof(double));
        double *y2 = (double *)malloc(nu * sizeof(double));
        for (size_t i = 0; i < nu; i++) x[i] = (double)i;

        loop_unswitching_demo(x, y1, nu, 1);
        loop_unswitching_demo(x, y2, nu, 0);
        printf("  loop_unswitching:   y[50] cond=1: %.1f, cond=0: %.1f\n", y1[50], y2[50]);

        free(x); free(y1); free(y2);
    }

    /* Strength reduction */
    {
        double r = strength_reduce_mul_to_add(0.0, 1000);
        printf("  strength_reduce:    base=0 + 1000*1 = %.0f\n", r);
    }

    /* Induction variable */
    {
        size_t ni = 10;
        double *xi = (double *)malloc(ni * sizeof(double));
        induction_var_opt_demo(xi, ni, 3.5);
        printf("  induction_var:      [0]=%.1f [5]=%.1f [9]=%.1f (factor=3.5)\n",
               xi[0], xi[5], xi[9]);
        free(xi);
    }

    /* --- SECTION 9: Speedup Summary --- */
    printf("\n--- Speedup Summary ---\n\n");

    if (bw_scalar > 0.0) printf("  DAXPY SIMD/scalar speedup:    %.2fx\n", bw_auto / bw_scalar);
    if (dot_scalar > 0.0) printf("  DOT   SIMD/scalar speedup:    %.2fx\n", dot_simd / dot_scalar);
    if (dot_scalar > 0.0) printf("  DOT   unroll8/scalar speedup: %.2fx\n", dot_unroll / dot_scalar);

    /* --- SECTION 10: Methodology --- */
    printf("\n--- Performance Engineering Methodology ---\n\n");
    printf("  1. Measure baseline (scalar, naive loop order)\n");
    printf("  2. Classify kernel with Roofline (compute vs memory bound)\n");
    printf("  3. Memory-bound: apply cache blocking, loop fusion, prefetch\n");
    printf("  4. Compute-bound: apply SIMD, loop unrolling, ILP\n");
    printf("  5. Profile, iterate, verify correctness after each transform\n");

    printf("\n=== Demo Complete ===\n");
    return 0;
}
