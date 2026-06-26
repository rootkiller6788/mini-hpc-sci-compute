#include "simd_vector.h"
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

void sv_simd_func(float *a, float *b, float *c, int i)
{
    c[i] = a[i] + b[i] * 2.0f;
}

void sv_demo_simd_basic(int n)
{
    int i;
    float *a = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *b = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *c = (float *)aligned_alloc(64, (size_t)n * sizeof(float));

    for (i = 0; i < n; i++) {
        a[i] = (float)i;
        b[i] = (float)(n - i);
    }

    printf("[simd_basic] n=%d\n", n);
#pragma omp simd
    for (i = 0; i < n; i++) {
        c[i] = a[i] + b[i] * 2.0f;
    }

    printf("  c[0]=%.1f c[%d]=%.1f c[%d]=%.1f\n",
           c[0], n / 4, c[n / 4], n - 1, c[n - 1]);

    free(a);
    free(b);
    free(c);
}

void sv_demo_simd_reduction(int n)
{
    int i;
    double sum = 0.0;

    printf("[simd_reduction] n=%d\n", n);
#pragma omp simd reduction(+:sum)
    for (i = 0; i < n; i++) {
        sum += (double)i;
    }

    printf("  sum=%13.0f (expect %.0f)\n", sum, (double)(n - 1) * n / 2.0);
}

void sv_demo_simd_aligned(int n)
{
    int i;
    float *a = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *b = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *c = (float *)aligned_alloc(64, (size_t)n * sizeof(float));

    for (i = 0; i < n; i++) {
        a[i] = (float)(i + 1);
        b[i] = (float)(i - 1);
    }

    printf("[simd_aligned] n=%d (64-byte aligned)\n", n);
#pragma omp simd aligned(a, b, c: 64)
    for (i = 0; i < n; i++) {
        c[i] = a[i] * a[i] - b[i] * b[i];
    }

    printf("  c[0]=%.1f c[%d]=%.1f\n", c[0], n - 1, c[n - 1]);

    free(a);
    free(b);
    free(c);
}

void sv_demo_simd_safelen(int n)
{
    int i;
    double *a = (double *)malloc((size_t)n * sizeof(double));

    printf("[simd_safelen] n=%d safelen(8)\n", n);
#pragma omp simd safelen(8)
    for (i = 0; i < n; i++) {
        a[i] = (double)(i * i);
    }

    printf("  a[0]=%.0f a[%d]=%.0f a[%d]=%.0f\n",
           a[0], n / 2, a[n / 2], n - 1, a[n - 1]);

    free(a);
}

void sv_demo_gather_scatter(int n)
{
    int i;
    int *idx = (int *)malloc((size_t)n * sizeof(int));
    float *src = (float *)malloc((size_t)n * sizeof(float));
    float *dst = (float *)malloc((size_t)n * sizeof(float));

    for (i = 0; i < n; i++) {
        idx[i] = n - 1 - i;
        src[i] = (float)(i * 3);
    }

    printf("[gather_scatter] n=%d (reverse permutation)\n", n);
#pragma omp simd
    for (i = 0; i < n; i++) {
        dst[i] = src[idx[i]];
    }

    printf("  src[0]=%.0f -> dst[0]=%.0f (via idx[0]=%d)\n",
           src[0], dst[0], idx[0]);

    free(idx);
    free(src);
    free(dst);
}

void sv_demo_divergence(int n)
{
    int i;
    int count = 0;

    printf("[divergence] n=%d (branch inside simd)\n", n);
#pragma omp simd reduction(+:count)
    for (i = 0; i < n; i++) {
        if (i % 3 == 0) {
            count += 1;
        } else if (i % 2 == 0) {
            count += 2;
        }
    }

    printf("  count=%d\n", count);
}

void sv_demo_auto_vectorize(int n)
{
    int i;
    float *a = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *b = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *c_simd = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *c_auto = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    double t1, t2, t3;

    for (i = 0; i < n; i++) {
        a[i] = (float)(i * 0.01f);
        b[i] = (float)(i * 0.02f);
    }

    t1 = omp_get_wtime();
#pragma omp simd
    for (i = 0; i < n; i++) {
        c_simd[i] = a[i] * b[i] + a[i];
    }
    t2 = omp_get_wtime();

    for (i = 0; i < n; i++) {
        c_auto[i] = a[i] * b[i] + a[i];
    }
    t3 = omp_get_wtime();

    printf("[auto_vectorize] n=%d\n", n);
    printf("  omp simd time    = %.6f s\n", t2 - t1);
    printf("  auto-vec time    = %.6f s\n", t3 - t2);
    printf("  c_simd[%d]=%.4f c_auto[%d]=%.4f\n",
           n - 1, c_simd[n - 1], n - 1, c_auto[n - 1]);

    free(a);
    free(b);
    free(c_simd);
    free(c_auto);
}
