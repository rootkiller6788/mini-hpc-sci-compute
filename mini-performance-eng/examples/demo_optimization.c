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

typedef struct {
    char name[64];
    double (*fn)(size_t, const double *, const double *);
} bench_dot_t;

typedef struct {
    char name[64];
    void (*fn)(size_t, double, const double *, double *);
} bench_daxpy_t;

typedef struct {
    char name[64];
    void (*gemm)(const double *, const double *, double *, int, int, int, int);
} bench_gemm_block_t;

static double get_time(void)
{
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

static double bench_gflops_computed(size_t n, int iters, bench_dot_t *b)
{
    double *x = vec_aligned_alloc(n);
    double *y = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 1.0; }

    volatile double result = 0.0;
    double start = get_time();
    for (int iter = 0; iter < iters; iter++)
        result += b->fn(n, x, y);
    double elapsed = get_time() - start;

    double flops = (double)n * 2.0 * (double)iters;
    double gflops = flops / (elapsed * 1e9);
    free(x); free(y);
    return gflops;
}

static double bench_daxpy_gbytes(size_t n, int iters, bench_daxpy_t *b)
{
    double *x = vec_aligned_alloc(n);
    double *y = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 2.0; }

    double start = get_time();
    for (int iter = 0; iter < iters; iter++)
        b->fn(n, 0.5, x, y);
    double elapsed = get_time() - start;

    double bytes = (double)n * 3.0 * sizeof(double) * (double)iters;
    double gbytes = bytes / (elapsed * 1e9);
    free(x); free(y);
    return gbytes;
}

static double bench_gemm_gflops_block(int n, int iters, bench_gemm_block_t *b, int bs)
{
    int size = n * n;
    double *a = vec_aligned_alloc((size_t)size);
    double *bc = vec_aligned_alloc((size_t)size);
    double *c = vec_aligned_alloc((size_t)size);

    for (int i = 0; i < size; i++) { a[i] = 1.0; bc[i] = 1.0; }

    double start = get_time();
    for (int iter = 0; iter < iters; iter++)
        b->gemm(a, bc, c, n, n, n, bs);
    double elapsed = get_time() - start;

    double flops = 2.0 * (double)n * (double)n * (double)n * (double)iters;
    double gflops = flops / (elapsed * 1e9);
    free(a); free(bc); free(c);
    return gflops;
}

static double bench_gemm_order_gflops(int n, int iters, loop_order_t order)
{
    int size = n * n;
    double *a = vec_aligned_alloc((size_t)size);
    double *b = vec_aligned_alloc((size_t)size);
    double *c = vec_aligned_alloc((size_t)size);
    for (int i = 0; i < size; i++) { a[i] = 1.0; b[i] = 1.0; }

    double start = get_time();
    for (int iter = 0; iter < iters; iter++)
        gemm_loop_order(a, b, c, n, n, n, order);
    double elapsed = get_time() - start;

    double flops = 2.0 * (double)n * (double)n * (double)n * (double)iters;
    double gflops = flops / (elapsed * 1e9);
    free(a); free(b); free(c);
    return gflops;
}

static double bench_prefetch_stream(size_t n, int iters, size_t dist)
{
    double *src = vec_aligned_alloc(n);
    double *dst = vec_aligned_alloc(n);
    for (size_t i = 0; i < n; i++) src[i] = (double)i;

    double start = get_time();
    for (int iter = 0; iter < iters; iter++)
        prefetch_stream_read(src, dst, n, dist);
    double elapsed = get_time() - start;

    double bytes = (double)n * sizeof(double) * 2.0 * (double)iters;
    double gbytes = bytes / (elapsed * 1e9);
    free(src); free(dst);
    return gbytes;
}

int main(void)
{
    printf("===============================================================\n");
    printf("  mini-performance-eng: Full Optimization Pipeline Demo\n");
    printf("===============================================================\n\n");

    size_t n = 1 << 20;
    int iters = 100;

    /* --- Phase 1: Characterize Hardware --- */
    printf("=== Phase 1: Hardware Characterization ===\n\n");

    printf("ISA:         %s (%zu bits)\n", vec_isa_detect(), vec_width_bits());

    cache_hierarchy_t cache;
    cache_hierarchy_detect(&cache);
    printf("L1 Cache:    %zu KB\n", cache.l1_size / 1024);
    printf("L2 Cache:    %zu KB\n", cache.l2_size / 1024);
    printf("L3 Cache:    %zu MB\n", cache.l3_size / (1024 * 1024));
    printf("Cache Line:  %zu B\n", cache.cache_line);

    roofline_model_t model;
    roofline_init(&model, ROOFLINE_ARCH_CPU_ZEN4);
    roofline_add_cache_level(&model, 2000.0, "L1");
    roofline_add_cache_level(&model, 1000.0, "L2");
    roofline_add_cache_level(&model, 500.0, "L3");
    roofline_print_model(&model);

    /* --- Phase 2: Baseline Measurements --- */
    printf("\n=== Phase 2: Baseline Measurements ===\n\n");

    bench_daxpy_t daxpy_baseline = { "scalar", vec_daxpy_scalar };
    double daxpy_baseline_bw = bench_daxpy_gbytes(n, iters, &daxpy_baseline);

    bench_dot_t dot_baseline = { "scalar", vec_dot_scalar };
    double dot_baseline_gf = bench_gflops_computed(n, iters, &dot_baseline);

    printf("  DAXPY (scalar):  %.3f GB/s\n", daxpy_baseline_bw);
    printf("  DOT   (scalar):  %.3f GFLOPS\n", dot_baseline_gf);

    double daxpy_ai = 1.0 / (3.0 * (double)sizeof(double));
    double dot_ai = 2.0 / (2.0 * (double)sizeof(double));

    roofline_kernel_t daxpy_kern, dot_kern;
    roofline_analyze_kernel(&daxpy_kern, &model, daxpy_ai, daxpy_baseline_bw * 8.0 / 3.0);
    roofline_analyze_kernel(&dot_kern, &model, dot_ai, dot_baseline_gf);

    printf("  DAXPY class:     %s\n", roofline_bound_string(daxpy_kern.bound));
    printf("  DOT   class:     %s\n", roofline_bound_string(dot_kern.bound));

    /* --- Phase 3: Vectorization --- */
    printf("\n=== Phase 3: Vectorization (SIMD) ===\n\n");

    bench_daxpy_t daxpy_vec = { "SIMD", vec_daxpy_auto };
    double daxpy_vec_bw = bench_daxpy_gbytes(n, iters, &daxpy_vec);

    bench_dot_t dot_vec = { "SIMD", vec_dot_auto };
    double dot_vec_gf = bench_gflops_computed(n, iters, &dot_vec);

    printf("  DAXPY (SIMD):  %.3f GB/s  (%.2fx over scalar)\n",
           daxpy_vec_bw, daxpy_vec_bw / daxpy_baseline_bw);
    printf("  DOT   (SIMD):  %.3f GFLOPS (%.2fx over scalar)\n",
           dot_vec_gf, dot_vec_gf / dot_baseline_gf);

    /* --- Phase 4: Loop Unrolling --- */
    printf("\n=== Phase 4: Loop Unrolling ===\n\n");

    bench_daxpy_t daxpy_unroll4 = { "unroll4", loop_unroll_daxpy4 };
    bench_daxpy_t daxpy_unroll8 = { "unroll8", loop_unroll_daxpy8 };
    double daxpy_u4 = bench_daxpy_gbytes(n, iters, &daxpy_unroll4);
    double daxpy_u8 = bench_daxpy_gbytes(n, iters, &daxpy_unroll8);

    printf("  DAXPY (unroll4): %.3f GB/s (%.2fx)\n", daxpy_u4, daxpy_u4 / daxpy_baseline_bw);
    printf("  DAXPY (unroll8): %.3f GB/s (%.2fx)\n", daxpy_u8, daxpy_u8 / daxpy_baseline_bw);

    {
        double dot_r;
        double *x = vec_aligned_alloc(n);
        double *y = vec_aligned_alloc(n);
        for (size_t i = 0; i < n; i++) { x[i] = 1.0; y[i] = 1.0; }
        double start = get_time();
        for (int iter = 0; iter < iters; iter++)
            loop_unroll_dot8(n, x, y, &dot_r);
        double elapsed = get_time() - start;
        double flops = (double)n * 2.0 * (double)iters;
        double dot_u8 = flops / (elapsed * 1e9);
        printf("  DOT   (unroll8): %.3f GFLOPS (%.2fx)\n", dot_u8, dot_u8 / dot_baseline_gf);
        free(x); free(y);
        UNUSED(dot_r);
    }

    /* --- Phase 5: Multi-Accumulator Reduction --- */
    printf("\n=== Phase 5: Multi-Accumulator Reduction ===\n\n");

    const int acc_configs[] = { 1, 2, 4, 8, 16 };
    {
        double *x = vec_aligned_alloc(n);
        for (size_t i = 0; i < n; i++) x[i] = 1.0;
        for (int ai = 0; ai < 5; ai++) {
            int a = acc_configs[ai];
            double start = get_time();
            volatile double s = 0.0;
            for (int iter = 0; iter < iters; iter++)
                s += loop_accumulate_parallel(n, x, a);
            double elapsed = get_time() - start;
            double flops = (double)n * (double)iters;
            double gf = flops / (elapsed * 1e9);
            printf("  acc=%2d: %.3f GFLOPS (%.2fx)\n", a, gf, gf / dot_baseline_gf);
            UNUSED(s);
        }
        free(x);
    }

    /* --- Phase 6: Cache Blocking & Loop Ordering --- */
    printf("\n=== Phase 6: Cache Blocking & Loop Ordering ===\n\n");

    {
        int mn = 256;
        int m_iters = 20;
        loop_order_t orders[] = { LOOP_ORDER_IJK, LOOP_ORDER_JIK, LOOP_ORDER_IKJ,
                                  LOOP_ORDER_JKI, LOOP_ORDER_KIJ, LOOP_ORDER_KJI };
        const char *onames[] = { "IJK", "JIK", "IKJ", "JKI", "KIJ", "KJI" };

        double best = 0.0;
        int best_idx = 0;
        for (int o = 0; o < 6; o++) {
            double gf = bench_gemm_order_gflops(mn, m_iters, orders[o]);
            printf("  order=%-4s: %.3f GFLOPS\n", onames[o], gf);
            if (gf > best) { best = gf; best_idx = o; }
        }
        printf("  >> Best order: %s (%.3f GFLOPS)\n", onames[best_idx], best);
    }

    /* Cache blocking */
    printf("\n  Cache Blocking:\n");
    {
        int mn = 256;
        int m_iters = 20;
        bench_gemm_block_t bench_ikj = { "ikj", gemm_blocked_ikj };
        bench_gemm_block_t bench_ijk = { "ijk", gemm_blocked_ijk };
        bench_gemm_block_t bench_jik = { "jik", gemm_blocked_jik };

        double best_block = 0.0;
        int best_bs = 0;
        int block_sizes[] = { 8, 16, 32, 64, 128, 256 };
        for (int bsi = 0; bsi < 6; bsi++) {
            int bs = block_sizes[bsi];
            if (bs > mn) continue;
            double gf = bench_gemm_gflops_block(mn, m_iters, &bench_ikj, bs);
            printf("  blocked_ikj(bs=%3d): %.3f GFLOPS\n", bs, gf);
            if (gf > best_block) { best_block = gf; best_bs = bs; }
        }
        printf("  >> Best block size: %d (%.3f GFLOPS)\n", best_bs, best_block);

        double gf_ikj_128 = bench_gemm_gflops_block(mn, m_iters, &bench_ikj, 64);
        double gf_ijk_64 = bench_gemm_gflops_block(mn, m_iters, &bench_ijk, 64);
        double gf_jik_64 = bench_gemm_gflops_block(mn, m_iters, &bench_jik, 64);
        printf("  blocked_ijk(bs=64): %.3f GFLOPS\n", gf_ijk_64);
        printf("  blocked_jik(bs=64): %.3f GFLOPS\n", gf_jik_64);
        UNUSED(gf_ikj_128);
    }

    /* --- Phase 7: Prefetching --- */
    printf("\n=== Phase 7: Prefetching ===\n\n");

    size_t pn = 1 << 22;
    int pn_iters = 100;

    for (int di = 0; di <= 4; di++) {
        size_t dist = (size_t)(di * 2);
        double bw = bench_prefetch_stream(pn, pn_iters, dist);
        printf("  prefetch_stream(dist=%2zu): %.3f GB/s\n", dist, bw);
    }

    /* --- Phase 8: Optimization Pipeline --- */
    printf("\n=== Phase 8: End-to-End Pipeline ===\n\n");

    printf("  Stage 0 (baseline):       scalar (no optimization)\n");
    printf("  Stage 1 (loop order):     ikj ordering for stride-1 inner\n");
    printf("  Stage 2 (unrolling):      4x/8x unrolling for ILP\n");
    printf("  Stage 3 (SIMD):           AVX2/AVX-512 vectorization\n");
    printf("  Stage 4 (blocking):       L1 cache tiling (32-128)\n");
    printf("  Stage 5 (prefetch):       software prefetch injection\n");
    printf("  Stage 6 (multi-acc):      multiple accumulators for FP pipe\n");
    printf("  Stage 7 (roofline):       classify & target bottleneck\n");

    /* --- Phase 9: Final Speedup Table --- */
    printf("\n=== Phase 9: Complete Speedup Summary ===\n\n");

    double daxpy_best = daxpy_vec_bw;
    double dot_best = dot_vec_gf;

    printf("  Metric               Baseline      Optimized       Speedup\n");
    printf("  ----------------      ----------    ----------      -------\n");
    printf("  DAXPY BW (GB/s)       %8.3f     %8.3f       %6.2fx\n",
           daxpy_baseline_bw, daxpy_best,
           daxpy_baseline_bw > 0 ? daxpy_best / daxpy_baseline_bw : 0.0);
    printf("  DOT GFLOPS            %8.3f     %8.3f       %6.2fx\n",
           dot_baseline_gf, dot_best,
           dot_baseline_gf > 0 ? dot_best / dot_baseline_gf : 0.0);

    /* Roofline efficiency */
    double daxpy_eff = roofline_efficiency(&model, daxpy_ai,
                                            daxpy_best * 8.0 / 3.0);
    double dot_eff = roofline_efficiency(&model, dot_ai, dot_best);
    printf("  DAXPY Roofline Eff    %8.3f%%     %8.3f%%      %6.2fx\n",
           0.0, daxpy_eff, 0.0);
    printf("  DOT Roofline Eff      %8.3f%%     %8.3f%%      %6.2fx\n",
           0.0, dot_eff, 0.0);

    /* --- Phase 10: Recommendations --- */
    printf("\n=== Phase 10: Recommendations ===\n\n");

    printf("  For memory-bound kernels (DAXPY, stream operations):\n");
    printf("    - Use non-temporal stores for write-only streams\n");
    printf("    - Fuse adjacent loops to increase AI\n");
    printf("    - Apply cache blocking for nested-loop kernels\n");
    printf("    - Use software prefetch in critical loops\n\n");

    printf("  For compute-bound kernels (DOT, GEMM, FFT):\n");
    printf("    - Maximize vectorization (SIMD + FMA)\n");
    printf("    - Increase ILP via loop unrolling\n");
    printf("    - Use multiple accumulators for FP instruction pipe\n");
    printf("    - Consider mixed precision (FP16/BF16) where possible\n\n");

    printf("  General guidelines:\n");
    printf("    - Profile first, optimize the bottleneck\n");
    printf("    - Measure each optimization step independently\n");
    printf("    - Verify numerical correctness after each transform\n");
    printf("    - Prefer compiler auto-vectorization before intrinsics\n");

    printf("\n============================= End Demo =============================\n");
    return 0;
}
