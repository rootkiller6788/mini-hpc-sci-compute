#include "cache_blocking.h"
#include "vectorization_opt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double rand_double(void)
{
    return (double)rand() / (double)RAND_MAX;
}

static double bench_gemm(void (*gemm)(const double *, const double *, double *,
                                       int, int, int, int),
                          int n, int bs)
{
    int size = n * n;
    double *a = (double *)malloc(size * sizeof(double));
    double *b = (double *)malloc(size * sizeof(double));
    double *c = (double *)malloc(size * sizeof(double));

    for (int i = 0; i < size; i++) {
        a[i] = rand_double();
        b[i] = rand_double();
    }

    clock_t start = clock();
    gemm(a, b, c, n, n, n, bs);
    clock_t end = clock();

    double elapsed = (double)(end - start) / (double)CLOCKS_PER_SEC;
    double flops = 2.0 * (double)n * (double)n * (double)n;
    double gflops = flops / (elapsed * 1e9);

    free(a); free(b); free(c);
    return gflops;
}

int main(void)
{
    cache_hierarchy_t cache;
    cache_hierarchy_detect(&cache);
    printf("Cache hierarchy: L1=%zu KB, L2=%zu KB, L3=%zu MB, line=%zu\n",
           cache.l1_size / 1024, cache.l2_size / 1024,
           cache.l3_size / (1024 * 1024), cache.cache_line);

    double tile_l1 = blocking_tile_size(cache.l1_size, sizeof(double), 3, 0.5);
    printf("Blocking tile for L1: %.0f elements\n", tile_l1);

    printf("\n=== Loop Order Performance (N=512) ===\n");
    loop_order_t orders[] = { LOOP_ORDER_IJK, LOOP_ORDER_JIK, LOOP_ORDER_IKJ,
                              LOOP_ORDER_JKI, LOOP_ORDER_KIJ, LOOP_ORDER_KJI };
    const char *order_names[] = { "IJK", "JIK", "IKJ", "JKI", "KIJ", "KJI" };

    for (int o = 0; o < 6; o++) {
        int n = 256;
        int size = n * n;
        double *a = (double *)malloc(size * sizeof(double));
        double *b = (double *)malloc(size * sizeof(double));
        double *c = (double *)malloc(size * sizeof(double));
        for (int i = 0; i < size; i++) { a[i] = rand_double(); b[i] = rand_double(); }

        clock_t start = clock();
        gemm_loop_order(a, b, c, n, n, n, orders[o]);
        clock_t end = clock();

        double elapsed = (double)(end - start) / CLOCKS_PER_SEC;
        double flops = 2.0 * (double)n * (double)n * (double)n;
        double gflops = flops / (elapsed * 1e9);
        printf("  %-4s: %.3f GFLOPS (%.6f sec)\n", order_names[o], gflops, elapsed);

        free(a); free(b); free(c);
    }

    printf("\n=== Blocked vs Unblocked (N=256) ===\n");
    {
        int n = 256;
        printf("  blocked_ikj(bs=64):    %.3f GFLOPS\n",
               bench_gemm((void (*)(const double *, const double *, double *,
                                    int, int, int, int))gemm_blocked_ikj, n, 64));
        /* gemm_blocked_auto uses different signature; benchmark directly */
        {
            int size = n * n;
            double *a = (double *)malloc(size * sizeof(double));
            double *b = (double *)malloc(size * sizeof(double));
            double *c = (double *)malloc(size * sizeof(double));
            for (int i = 0; i < size; i++) { a[i] = rand_double(); b[i] = rand_double(); }
            clock_t start = clock();
            gemm_blocked_auto(a, b, c, n, n, n, &cache);
            clock_t end = clock();
            double elapsed = (double)(end - start) / CLOCKS_PER_SEC;
            double flops = 2.0 * (double)n * (double)n * (double)n;
            printf("  blocked_auto(L1):      %.3f GFLOPS\n", flops / (elapsed * 1e9));
            free(a); free(b); free(c);
        }
    }

    printf("\n=== Cache-Oblivious (N=256, threshold=64) ===\n");
    {
        int nn = 256;
        int size = nn * nn;
        double *a = (double *)malloc(size * sizeof(double));
        double *b = (double *)malloc(size * sizeof(double));
        double *c = (double *)malloc(size * sizeof(double));
        for (int i = 0; i < size; i++) { a[i] = rand_double(); b[i] = rand_double(); }

        clock_t start = clock();
        matmul_cache_oblivious(a, b, c, nn, 64);
        clock_t end = clock();
        double elapsed = (double)(end - start) / CLOCKS_PER_SEC;
        double flops = 2.0 * (double)nn * (double)nn * (double)nn;
        printf("  oblivious(threshold=64): %.3f GFLOPS (%.6f sec)\n",
               flops / (elapsed * 1e9), elapsed);

        memset(c, 0, size * sizeof(double));
        start = clock();
        matmul_blocked_explicit(a, b, c, nn, 64);
        end = clock();
        elapsed = (double)(end - start) / CLOCKS_PER_SEC;
        printf("  explicit_ikj(bs=64):     %.3f GFLOPS (%.6f sec)\n",
               flops / (elapsed * 1e9), elapsed);

        free(a); free(b); free(c);
    }

    printf("\n=== Morton/Z-order Demo ===\n");
    for (size_t y = 0; y < 4; y++) {
        for (size_t x = 0; x < 4; x++)
            printf("%3zu ", morton_encode_2d(x, y));
        printf("\n");
    }

    return 0;
}
