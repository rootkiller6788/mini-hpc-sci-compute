#include "loop_transform.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

void loop_unroll_daxpy(size_t n, double a,
                       const double *x, double *y)
{
    for (size_t i = 0; i < n; i++)
        y[i] += a * x[i];
}

void loop_unroll_daxpy4(size_t n, double a,
                        const double *x, double *y)
{
    size_t i = 0;
    size_t n4 = n - (n % 4);
    for (; i < n4; i += 4) {
        y[i]     += a * x[i];
        y[i + 1] += a * x[i + 1];
        y[i + 2] += a * x[i + 2];
        y[i + 3] += a * x[i + 3];
    }
    for (; i < n; i++)
        y[i] += a * x[i];
}

void loop_unroll_daxpy8(size_t n, double a,
                        const double *x, double *y)
{
    size_t i = 0;
    size_t n8 = n - (n % 8);
    for (; i < n8; i += 8) {
        y[i]     += a * x[i];
        y[i + 1] += a * x[i + 1];
        y[i + 2] += a * x[i + 2];
        y[i + 3] += a * x[i + 3];
        y[i + 4] += a * x[i + 4];
        y[i + 5] += a * x[i + 5];
        y[i + 6] += a * x[i + 6];
        y[i + 7] += a * x[i + 7];
    }
    for (; i < n; i++)
        y[i] += a * x[i];
}

void loop_unroll_dot4(size_t n, const double *x, const double *y,
                      double *result)
{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    size_t n4 = n - (n % 4);
    for (; i < n4; i += 4) {
        s0 += x[i]     * y[i];
        s1 += x[i + 1] * y[i + 1];
        s2 += x[i + 2] * y[i + 2];
        s3 += x[i + 3] * y[i + 3];
    }
    *result = s0 + s1 + s2 + s3;
    for (; i < n; i++)
        *result += x[i] * y[i];
}

void loop_unroll_dot8(size_t n, const double *x, const double *y,
                      double *result)
{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
    size_t i = 0;
    size_t n8 = n - (n % 8);
    for (; i < n8; i += 8) {
        s0 += x[i]     * y[i];
        s1 += x[i + 1] * y[i + 1];
        s2 += x[i + 2] * y[i + 2];
        s3 += x[i + 3] * y[i + 3];
        s4 += x[i + 4] * y[i + 4];
        s5 += x[i + 5] * y[i + 5];
        s6 += x[i + 6] * y[i + 6];
        s7 += x[i + 7] * y[i + 7];
    }
    *result = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
    for (; i < n; i++)
        *result += x[i] * y[i];
}

void loop_fusion_demo(const double *a, const double *b,
                      double *c, double *d, size_t n)
{
    /* Fused: c[i] = a[i]+b[i], d[i] = a[i]*b[i] in one pass */
    for (size_t i = 0; i < n; i++) {
        double ai = a[i];
        double bi = b[i];
        c[i] = ai + bi;
        d[i] = ai * bi;
    }
}

void loop_distribution_demo(const double *a, const double *b,
                             double *c, size_t n)
{
    /* Loop 1 */
    for (size_t i = 0; i < n; i++)
        c[i] = a[i] + b[i];
    /* Loop 2 — distributable to separate threads */
    for (size_t i = 0; i < n; i++)
        c[i] = c[i] * c[i];
}

void matrix_transpose_loop_interchange(const double *src, double *dst,
                                        size_t rows, size_t cols)
{
    /* stride-1 write after interchange */
    for (size_t j = 0; j < cols; j++)
        for (size_t i = 0; i < rows; i++)
            dst[j * rows + i] = src[i * cols + j];
}

void matrix_sum_rows_loop_interchange(const double *src, double *dst,
                                       size_t rows, size_t cols)
{
    /* stride-1 inner: sum rows */
    for (size_t i = 0; i < rows; i++) {
        double sum = 0.0;
        for (size_t j = 0; j < cols; j++)
            sum += src[i * cols + j];
        dst[i] = sum;
    }
}

void matrix_sum_cols_loop_interchange(const double *src, double *dst,
                                       size_t rows, size_t cols)
{
    /* stride-1 inner: sum cols */
    for (size_t j = 0; j < cols; j++) {
        double sum = 0.0;
        for (size_t i = 0; i < rows; i++)
            sum += src[i * cols + j];
        dst[j] = sum;
    }
}

double loop_invariant_motion_demo(const double *x, const double *y,
                                  size_t n, double alpha, double beta)
{
    double sum = 0.0;
    double c = alpha * beta;
    for (size_t i = 0; i < n; i++)
        sum += c * x[i] + y[i];
    return sum;
}

void strength_reduction_demo(const int *pos, int stride,
                             double *dest, size_t n)
{
    /* replaces multiplication with addition */
    int current = 0;
    for (size_t i = 0; i < n; i++) {
        dest[i] = (double)current;
        current += stride;
    }
    (void)pos;
}

void induction_var_opt_demo(double *x, size_t n, double factor)
{
    /* factor*i computed additively */
    double cur = 0.0;
    for (size_t i = 0; i < n; i++) {
        x[i] = cur;
        cur += factor;
    }
}

void loop_peeling_demo(const double *src, double *dst,
                       size_t n, size_t align)
{
    size_t i = 0;
    size_t misalign = ((uintptr_t)dst) % align;
    if (misalign != 0) {
        size_t peel = (align - misalign) / sizeof(double);
        for (; i < peel && i < n; i++)
            dst[i] = src[i];
    }
    for (; i + 3 < n; i += 4) {
        dst[i]     = src[i];
        dst[i + 1] = src[i + 1];
        dst[i + 2] = src[i + 2];
        dst[i + 3] = src[i + 3];
    }
    for (; i < n; i++)
        dst[i] = src[i];
}

static void matmul_ijk(double *a, double *b, double *c, int n)
{
    memset(c, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++)
                c[i * n + j] += a[i * n + k] * b[k * n + j];
}

static void matmul_ikj(double *a, double *b, double *c, int n)
{
    memset(c, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++)
                c[i * n + j] += aik * b[k * n + j];
        }
}

static void matmul_jik(double *a, double *b, double *c, int n)
{
    memset(c, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++)
                sum += a[i * n + k] * b[k * n + j];
            c[i * n + j] = sum;
        }
}

void loop_interchange_matmul(double *a, double *b, double *c,
                             int n, int order_type)
{
    switch (order_type) {
    case 0: matmul_ijk(a, b, c, n); break;
    case 1: matmul_ikj(a, b, c, n); break;
    case 2: matmul_jik(a, b, c, n); break;
    default: matmul_ikj(a, b, c, n); break;
    }
}

double loop_unroll_reduction(size_t n, const double *x, int unroll_factor)
{
    if (unroll_factor <= 0) unroll_factor = 1;
    size_t u = (size_t)unroll_factor;
    double *acc = (double *)calloc(u, sizeof(double));
    if (!acc) {
        double s = 0.0;
        for (size_t i = 0; i < n; i++) s += x[i];
        return s;
    }
    size_t i = 0;
    size_t nu = n - (n % u);
    for (; i < nu; i += u)
        for (size_t j = 0; j < u; j++)
            acc[j] += x[i + j];
    double total = 0.0;
    for (size_t j = 0; j < u; j++)
        total += acc[j];
    for (; i < n; i++)
        total += x[i];
    free(acc);
    return total;
}

void loop_fusion_2d_conv(const double *input, const double *kernel,
                          double *output,
                          int w, int h, int kw, int kh)
{
    /* Fused: horizontal + vertical pass in single output loop */
    int pad = kw / 2;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            double sum = 0.0;
            for (int ky = 0; ky < kh; ky++) {
                int iy = y + ky - pad;
                if (iy < 0 || iy >= h) continue;
                for (int kx = 0; kx < kw; kx++) {
                    int ix = x + kx - pad;
                    if (ix < 0 || ix >= w) continue;
                    sum += input[iy * w + ix] * kernel[ky * kw + kx];
                }
            }
            output[y * w + x] = sum;
        }
    }
}

void loop_distribution_parallel(const double *a, double *b,
                                 double *c, size_t n)
{
    /* Distributable phase 1 */
    for (size_t i = 0; i < n; i++)
        b[i] = a[i] * a[i];
    /* Distributable phase 2 */
    for (size_t i = 0; i < n; i++)
        c[i] = sqrt(b[i]);
}

void loop_peel_alignment(const double *src, double *dst,
                          size_t n, size_t byte_align)
{
    size_t i = 0;
    size_t align_dbl = byte_align / sizeof(double);
    if (align_dbl == 0) align_dbl = 1;
    uintptr_t addr = (uintptr_t)dst;
    size_t misalign = (addr % byte_align) / sizeof(double);
    size_t peel = misalign ? (align_dbl - misalign) : 0;
    if (peel > n) peel = n;
    for (; i < peel; i++)
        dst[i] = src[i];
    for (; i + align_dbl <= n; i += align_dbl)
        for (size_t j = 0; j < align_dbl; j++)
            dst[i + j] = src[i + j];
    for (; i < n; i++)
        dst[i] = src[i];
}

double loop_accumulate_parallel(size_t n, const double *x,
                                int accumulators)
{
    if (accumulators <= 0) accumulators = 1;
    size_t na = (size_t)accumulators;
    double *acc = (double *)calloc(na, sizeof(double));
    if (!acc) {
        double s = 0.0;
        for (size_t i = 0; i < n; i++) s += x[i];
        return s;
    }
    size_t i = 0;
    size_t nu = n - (n % na);
    for (; i < nu; i += na)
        for (size_t j = 0; j < na; j++)
            acc[j] += x[i + j];
    double total = 0.0;
    for (size_t j = 0; j < na; j++)
        total += acc[j];
    for (; i < n; i++)
        total += x[i];
    free(acc);
    return total;
}

double strength_reduce_mul_to_add(double base, size_t n)
{
    double acc = base;
    for (size_t i = 0; i < n; i++)
        acc += 1.0;
    return acc;
}

void loop_unswitching_demo(const double *x, double *y,
                            size_t n, int condition)
{
    if (condition) {
        for (size_t i = 0; i < n; i++)
            y[i] = x[i] * 2.0 + 1.0;
    } else {
        for (size_t i = 0; i < n; i++)
            y[i] = x[i] * 3.0 - 1.0;
    }
}

void loop_tiling_1d(const double *src, double *dst,
                     size_t n, size_t tile_size)
{
    if (tile_size == 0) tile_size = 64;
    for (size_t i0 = 0; i0 < n; i0 += tile_size) {
        size_t nmax = (i0 + tile_size < n) ? i0 + tile_size : n;
        for (size_t i = i0; i < nmax; i++)
            dst[i] = src[i] * 2.0;
    }
}
