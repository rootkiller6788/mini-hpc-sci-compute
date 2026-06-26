#include "cache_blocking.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

double blocking_tile_size(size_t cache_size, size_t elem_size,
                          int num_arrays, double fill_fraction)
{
    if (num_arrays <= 0) num_arrays = 1;
    if (fill_fraction <= 0.0 || fill_fraction > 1.0) fill_fraction = 0.7;
    double total_bytes = (double)cache_size * fill_fraction;
    double bytes_per_array = total_bytes / (double)num_arrays;
    double elems = bytes_per_array / (double)elem_size;
    double tile_dim = sqrt(elems);
    double result = tile_dim > 1.0 ? tile_dim : 1.0;
    double rounded = floor(result);
    if (rounded < 1.0) rounded = 1.0;
    return (double)((size_t)rounded);
}

void cache_hierarchy_detect(cache_hierarchy_t *h)
{
    memset(h, 0, sizeof(*h));
    h->l1_size = CACHE_L1_SIZE_DEFAULT;
    h->l2_size = CACHE_L2_SIZE_DEFAULT;
    h->l3_size = CACHE_L3_SIZE_DEFAULT;
    h->cache_line = CACHE_LINE_SIZE;
    h->num_levels = 3;
}

void gemm_blocked_ijk(const double *a, const double *b, double *c,
                      int m, int n, int k, int block_size)
{
    memset(c, 0, m * n * sizeof(double));
    for (int i0 = 0; i0 < m; i0 += block_size) {
        int imax = i0 + block_size < m ? i0 + block_size : m;
        for (int j0 = 0; j0 < n; j0 += block_size) {
            int jmax = j0 + block_size < n ? j0 + block_size : n;
            for (int k0 = 0; k0 < k; k0 += block_size) {
                int kmax = k0 + block_size < k ? k0 + block_size : k;
                for (int i = i0; i < imax; i++) {
                    for (int kk = k0; kk < kmax; kk++) {
                        double aik = a[i * k + kk];
                        for (int j = j0; j < jmax; j++) {
                            c[i * n + j] += aik * b[kk * n + j];
                        }
                    }
                }
            }
        }
    }
}

void gemm_blocked_ikj(const double *a, const double *b, double *c,
                      int m, int n, int k, int block_size)
{
    memset(c, 0, m * n * sizeof(double));
    for (int i0 = 0; i0 < m; i0 += block_size) {
        int imax = i0 + block_size < m ? i0 + block_size : m;
        for (int k0 = 0; k0 < k; k0 += block_size) {
            int kmax = k0 + block_size < k ? k0 + block_size : k;
            for (int j0 = 0; j0 < n; j0 += block_size) {
                int jmax = j0 + block_size < n ? j0 + block_size : n;
                for (int i = i0; i < imax; i++) {
                    for (int kk = k0; kk < kmax; kk++) {
                        double aik = a[i * k + kk];
                        for (int j = j0; j < jmax; j++) {
                            c[i * n + j] += aik * b[kk * n + j];
                        }
                    }
                }
            }
        }
    }
}

void gemm_blocked_jik(const double *a, const double *b, double *c,
                      int m, int n, int k, int block_size)
{
    memset(c, 0, m * n * sizeof(double));
    for (int j0 = 0; j0 < n; j0 += block_size) {
        int jmax = j0 + block_size < n ? j0 + block_size : n;
        for (int i0 = 0; i0 < m; i0 += block_size) {
            int imax = i0 + block_size < m ? i0 + block_size : m;
            for (int k0 = 0; k0 < k; k0 += block_size) {
                int kmax = k0 + block_size < k ? k0 + block_size : k;
                for (int i = i0; i < imax; i++) {
                    for (int j = j0; j < jmax; j++) {
                        double sum = c[i * n + j];
                        for (int kk = k0; kk < kmax; kk++) {
                            sum += a[i * k + kk] * b[kk * n + j];
                        }
                        c[i * n + j] = sum;
                    }
                }
            }
        }
    }
}

void gemm_blocked_auto(const double *a, const double *b, double *c,
                       int m, int n, int k,
                       const cache_hierarchy_t *cache)
{
    double tile = blocking_tile_size(cache->l1_size, sizeof(double), 3, 0.5);
    int bs = (int)tile;
    if (bs < 16) bs = 16;
    if (bs > 256) bs = 256;
    gemm_blocked_ikj(a, b, c, m, n, k, bs);
}

static void gemm_ijk_naive(const double *a, const double *b, double *c,
                           int m, int n, int k)
{
    memset(c, 0, m * n * sizeof(double));
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            for (int kk = 0; kk < k; kk++)
                c[i * n + j] += a[i * k + kk] * b[kk * n + j];
}

static void gemm_jik_naive(const double *a, const double *b, double *c,
                           int m, int n, int k)
{
    memset(c, 0, m * n * sizeof(double));
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++) {
            double sum = 0.0;
            for (int kk = 0; kk < k; kk++)
                sum += a[i * k + kk] * b[kk * n + j];
            c[i * n + j] = sum;
        }
}

static void gemm_ikj_naive(const double *a, const double *b, double *c,
                           int m, int n, int k)
{
    memset(c, 0, m * n * sizeof(double));
    for (int i = 0; i < m; i++)
        for (int kk = 0; kk < k; kk++) {
            double aik = a[i * k + kk];
            for (int j = 0; j < n; j++)
                c[i * n + j] += aik * b[kk * n + j];
        }
}

static void gemm_jki_naive(const double *a, const double *b, double *c,
                           int m, int n, int k)
{
    memset(c, 0, m * n * sizeof(double));
    for (int j = 0; j < n; j++)
        for (int kk = 0; kk < k; kk++) {
            double bkj = b[kk * n + j];
            for (int i = 0; i < m; i++)
                c[i * n + j] += a[i * k + kk] * bkj;
        }
}

static void gemm_kij_naive(const double *a, const double *b, double *c,
                           int m, int n, int k)
{
    memset(c, 0, m * n * sizeof(double));
    for (int kk = 0; kk < k; kk++)
        for (int i = 0; i < m; i++) {
            double aik = a[i * k + kk];
            for (int j = 0; j < n; j++)
                c[i * n + j] += aik * b[kk * n + j];
        }
}

static void gemm_kji_naive(const double *a, const double *b, double *c,
                           int m, int n, int k)
{
    memset(c, 0, m * n * sizeof(double));
    for (int kk = 0; kk < k; kk++)
        for (int j = 0; j < n; j++) {
            double bkj = b[kk * n + j];
            for (int i = 0; i < m; i++)
                c[i * n + j] += a[i * k + kk] * bkj;
        }
}

void gemm_loop_order(const double *a, const double *b, double *c,
                     int m, int n, int k, loop_order_t order)
{
    switch (order) {
    case LOOP_ORDER_IJK: gemm_ijk_naive(a, b, c, m, n, k); break;
    case LOOP_ORDER_JIK: gemm_jik_naive(a, b, c, m, n, k); break;
    case LOOP_ORDER_IKJ: gemm_ikj_naive(a, b, c, m, n, k); break;
    case LOOP_ORDER_JKI: gemm_jki_naive(a, b, c, m, n, k); break;
    case LOOP_ORDER_KIJ: gemm_kij_naive(a, b, c, m, n, k); break;
    case LOOP_ORDER_KJI: gemm_kji_naive(a, b, c, m, n, k); break;
    }
}

static void add_matrices(int ma, int na, const double *a, int lda,
                         int mb, int nb, const double *b, int ldb,
                         double *c, int ldc)
{
    for (int i = 0; i < ma; i++)
        for (int j = 0; j < nb; j++)
            c[i * ldc + j] = a[i * lda + j] + b[i * ldb + j];
}

static void mul_matrices_recursive(const double *a, const double *b, double *c,
                                   int m, int n, int k,
                                   int ar, int ac, int br, int bc, int cr, int cc,
                                   int min_size)
{
    if (m <= min_size || n <= min_size || k <= min_size) {
        for (int i = 0; i < m; i++)
            for (int kk = 0; kk < k; kk++) {
                double aik = a[(ar + i) * ac + kk];
                for (int j = 0; j < n; j++)
                    c[(cr + i) * cc + j] += aik * b[(br + kk) * bc + j];
            }
        return;
    }
    int m2 = m / 2, n2 = n / 2, k2 = k / 2;
    /*
       C00 += A00*B00          C00 += A01*B10
       C01 += A00*B01          C01 += A01*B11
       C10 += A10*B00          C10 += A11*B10
       C11 += A10*B01          C11 += A11*B11
    */
    mul_matrices_recursive(a, b, c, m2, n2, k2,
                           ar, ac, br, bc, cr, cc, min_size);
    mul_matrices_recursive(a, b, c, m2, n2, k - k2,
                           ar, ac + k2, br + k2, bc, cr, cc, min_size);
    mul_matrices_recursive(a, b, c, m2, n - n2, k2,
                           ar, ac, br, bc + n2, cr, cc + n2, min_size);
    mul_matrices_recursive(a, b, c, m2, n - n2, k - k2,
                           ar, ac + k2, br + k2, bc + n2, cr, cc + n2, min_size);
    mul_matrices_recursive(a, b, c, m - m2, n2, k2,
                           ar + m2, ac, br, bc, cr + m2, cc, min_size);
    mul_matrices_recursive(a, b, c, m - m2, n2, k - k2,
                           ar + m2, ac, br + k2, bc + k2, cr + m2, cc, min_size);
    mul_matrices_recursive(a, b, c, m - m2, n - n2, k2,
                           ar + m2, ac, br, bc + n2, cr + m2, cc + n2, min_size);
    mul_matrices_recursive(a, b, c, m - m2, n - n2, k - k2,
                           ar + m2, ac + k2, br + k2, bc + n2, cr + m2, cc + n2, min_size);
}

void gemm_recursive_blocked(const double *a, const double *b, double *c,
                            int m, int n, int k,
                            int ar, int ac, int br, int bc, int cr, int cc,
                            int min_size)
{
    memset(c, 0, (size_t)m * (size_t)n * sizeof(double));
    mul_matrices_recursive(a, b, c, m, n, k, ar, ac, br, bc, cr, cc, min_size);
}

void conv2d_blocked(const double *input, const double *filter, double *output,
                    int h, int w, int ci, int co,
                    int kh, int kw, int block_h, int block_w)
{
    for (int oi = 0; oi < co; oi++) {
        for (int i0 = 0; i0 < h; i0 += block_h) {
            int i1 = (i0 + block_h < h) ? i0 + block_h : h;
            for (int j0 = 0; j0 < w; j0 += block_w) {
                int j1 = (j0 + block_w < w) ? j0 + block_w : w;
                for (int y = i0; y < i1; y++) {
                    for (int x = j0; x < j1; x++) {
                        double sum = 0.0;
                        for (int ii = 0; ii < ci; ii++)
                            for (int ky = 0; ky < kh; ky++)
                                for (int kx = 0; kx < kw; kx++)
                                    sum += input[((y + ky) * w + (x + kx)) * ci + ii]
                                         * filter[((oi * ci + ii) * kh + ky) * kw + kx];
                        output[(y * w + x) * co + oi] = sum;
                    }
                }
            }
        }
    }
}

size_t morton_encode_2d(size_t x, size_t y)
{
    size_t z = 0;
    for (int i = 0; i < (int)(sizeof(size_t) * 4); i++) {
        z |= (x & ((size_t)1 << i)) << i;
        z |= (y & ((size_t)1 << i)) << (i + 1);
    }
    return z;
}

void reorder_morton_2d(const double *src, double *dst,
                       size_t rows, size_t cols)
{
    for (size_t y = 0; y < rows; y++)
        for (size_t x = 0; x < cols; x++)
            dst[morton_encode_2d(x, y)] = src[y * cols + x];
}

void prefetch_range(const void *addr, size_t bytes, int temporal)
{
    size_t cache_lines = (bytes + CACHE_LINE_SIZE - 1) / CACHE_LINE_SIZE;
    const char *ptr = (const char *)addr;
    for (size_t i = 0; i < cache_lines; i++) {
#ifdef _MSC_VER
        _mm_prefetch(ptr + i * CACHE_LINE_SIZE,
                     temporal ? _MM_HINT_T0 : _MM_HINT_NTA);
#else
        __builtin_prefetch(ptr + i * CACHE_LINE_SIZE, 0, temporal ? 3 : 0);
#endif
    }
}

void streaming_store(double *dst, const double *src, size_t n)
{
    memcpy(dst, src, n * sizeof(double));
}

void numa_set_policy(numa_policy_t policy)
{
    (void)policy;
}

void *numa_alloc_interleaved(size_t size)
{
    return malloc(size);
}

void numa_first_touch_init(void *ptr, size_t size)
{
    double *p = (double *)ptr;
    size_t n = size / sizeof(double);
    for (size_t i = 0; i < n; i++)
        p[i] = 0.0;
}

double measure_cache_line(size_t stride, size_t iters)
{
    volatile double sum = 0.0;
    double *data = (double *)malloc(stride * sizeof(double));
    if (!data) return 0.0;
    for (size_t i = 0; i < stride; i++) data[i] = (double)i;
    for (size_t iter = 0; iter < iters; iter++)
        for (size_t i = 0; i < stride; i++)
            sum += data[i];
    free(data);
    return sum;
}

void cache_line_detect(size_t *line_size)
{
    *line_size = CACHE_LINE_SIZE;
}

size_t optimal_block_size(size_t cache_size, size_t elem_size)
{
    double t = blocking_tile_size(cache_size, elem_size, 3, 0.5);
    return (size_t)t;
}

void matmul_blocked_explicit(const double *a, const double *b, double *c,
                              int n, int bs)
{
    gemm_blocked_ikj(a, b, c, n, n, n, bs);
}

static void mul_rec(const double *a, const double *b, double *c,
                    int n, int threshold,
                    int ar, int ac, int br, int bc, int cr, int cc)
{
    if (n <= threshold) {
        for (int i = 0; i < n; i++)
            for (int kk = 0; kk < n; kk++) {
                double aik = a[(ar + i) * ac + kk];
                for (int j = 0; j < n; j++)
                    c[(cr + i) * cc + j] += aik * b[(br + kk) * bc + j];
            }
        return;
    }
    int h = n / 2;
    mul_rec(a, b, c, h, threshold, ar, ac, br, bc, cr, cc);
    mul_rec(a, b, c, h, threshold, ar, ac + h, br + h, bc, cr, cc);
    mul_rec(a, b, c, h, threshold, ar, ac, br, bc + h, cr, cc + h);
    mul_rec(a, b, c, h, threshold, ar, ac + h, br + h, bc + h, cr, cc + h);
    mul_rec(a, b, c, h, threshold, ar + h, ac, br, bc, cr + h, cc);
    mul_rec(a, b, c, h, threshold, ar + h, ac + h, br + h, bc, cr + h, cc);
    mul_rec(a, b, c, h, threshold, ar + h, ac, br, bc + h, cr + h, cc + h);
    mul_rec(a, b, c, h, threshold, ar + h, ac + h, br + h, bc + h, cr + h, cc + h);
}

void matmul_cache_oblivious(const double *a, const double *b, double *c,
                             int n, int threshold)
{
    memset(c, 0, (size_t)n * (size_t)n * sizeof(double));
    mul_rec(a, b, c, n, threshold, 0, 0, 0, 0, 0, 0);
}
