#include "vectorization_opt.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

double *vec_alloc_aligned(size_t n)
{
    return vec_aligned_alloc(n);
}

void vec_free_aligned(double *p)
{
    free(p);
}

void vec_daxpy_scalar(size_t n, double a,
                      const double *x, double *y)
{
    for (size_t i = 0; i < n; i++)
        y[i] += a * x[i];
}

void vec_daxpy_avx2(size_t n, double a,
                    const double *x, double *y)
{
    size_t i = 0;
#if defined(__AVX__)
    {
        __m256d va = _mm256_set1_pd(a);
        size_t n4 = n - (n % 4);
        for (; i < n4; i += 4) {
            __m256d vx = _mm256_loadu_pd(&x[i]);
            __m256d vy = _mm256_loadu_pd(&y[i]);
            vy = _mm256_fmadd_pd(va, vx, vy);
            _mm256_storeu_pd(&y[i], vy);
        }
    }
#endif
    for (; i < n; i++)
        y[i] += a * x[i];
}

void vec_daxpy_avx512(size_t n, double a,
                      const double *x, double *y)
{
    size_t i = 0;
#if defined(__AVX512F__)
    {
        __m512d va = _mm512_set1_pd(a);
        size_t n8 = n - (n % 8);
        for (; i < n8; i += 8) {
            __m512d vx = _mm512_loadu_pd(&x[i]);
            __m512d vy = _mm512_loadu_pd(&y[i]);
            vy = _mm512_fmadd_pd(va, vx, vy);
            _mm512_storeu_pd(&y[i], vy);
        }
    }
#endif
    for (; i < n; i++)
        y[i] += a * x[i];
}

void vec_daxpy_auto(size_t n, double a,
                    const double *x, double *y)
{
#if defined(__AVX512F__)
    vec_daxpy_avx512(n, a, x, y);
#elif defined(__AVX__)
    vec_daxpy_avx2(n, a, x, y);
#else
    vec_daxpy_scalar(n, a, x, y);
#endif
}

double vec_dot_scalar(size_t n, const double *x, const double *y)
{
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}

double vec_dot_avx2(size_t n, const double *x, const double *y)
{
    double sum = 0.0;
    size_t i = 0;
#if defined(__AVX__)
    {
        __m256d vsum = _mm256_setzero_pd();
        size_t n4 = n - (n % 4);
        for (; i < n4; i += 4) {
            __m256d vx = _mm256_loadu_pd(&x[i]);
            __m256d vy = _mm256_loadu_pd(&y[i]);
            vsum = _mm256_fmadd_pd(vx, vy, vsum);
        }
        double buf[4];
        _mm256_storeu_pd(buf, vsum);
        sum += buf[0] + buf[1] + buf[2] + buf[3];
    }
#endif
    for (; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}

double vec_dot_avx512(size_t n, const double *x, const double *y)
{
    double sum = 0.0;
    size_t i = 0;
#if defined(__AVX512F__)
    {
        __m512d vsum = _mm512_setzero_pd();
        size_t n8 = n - (n % 8);
        for (; i < n8; i += 8) {
            __m512d vx = _mm512_loadu_pd(&x[i]);
            __m512d vy = _mm512_loadu_pd(&y[i]);
            vsum = _mm512_fmadd_pd(vx, vy, vsum);
        }
        sum += _mm512_reduce_add_pd(vsum);
    }
#endif
    for (; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}

double vec_dot_neon(size_t n, const double *x, const double *y)
{
    double sum = 0.0;
    size_t i = 0;
#if defined(__ARM_NEON)
    {
        float64x2_t vsum = vdupq_n_f64(0.0);
        size_t n2 = n - (n % 2);
        for (; i < n2; i += 2) {
            float64x2_t vx = vld1q_f64(&x[i]);
            float64x2_t vy = vld1q_f64(&y[i]);
            vsum = vfmaq_f64(vsum, vx, vy);
        }
        double buf[2];
        vst1q_f64(buf, vsum);
        sum += buf[0] + buf[1];
    }
#endif
    for (; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}

double vec_dot_auto(size_t n, const double *x, const double *y)
{
#if defined(__AVX512F__)
    return vec_dot_avx512(n, x, y);
#elif defined(__AVX__)
    return vec_dot_avx2(n, x, y);
#elif defined(__ARM_NEON)
    return vec_dot_neon(n, x, y);
#else
    return vec_dot_scalar(n, x, y);
#endif
}

void vec_scale_avx2(size_t n, double s, const double *src, double *dst)
{
    size_t i = 0;
#if defined(__AVX__)
    {
        __m256d vs = _mm256_set1_pd(s);
        size_t n4 = n - (n % 4);
        for (; i < n4; i += 4) {
            __m256d vx = _mm256_loadu_pd(&src[i]);
            _mm256_storeu_pd(&dst[i], _mm256_mul_pd(vs, vx));
        }
    }
#endif
    for (; i < n; i++)
        dst[i] = s * src[i];
}

void vec_scale_avx512(size_t n, double s, const double *src, double *dst)
{
    size_t i = 0;
#if defined(__AVX512F__)
    {
        __m512d vs = _mm512_set1_pd(s);
        size_t n8 = n - (n % 8);
        for (; i < n8; i += 8) {
            __m512d vx = _mm512_loadu_pd(&src[i]);
            _mm512_storeu_pd(&dst[i], _mm512_mul_pd(vs, vx));
        }
    }
#endif
    for (; i < n; i++)
        dst[i] = s * src[i];
}

void vec_scale_neon(size_t n, double s, const double *src, double *dst)
{
    size_t i = 0;
#if defined(__ARM_NEON)
    {
        float64x2_t vs = vdupq_n_f64(s);
        size_t n2 = n - (n % 2);
        for (; i < n2; i += 2) {
            float64x2_t vx = vld1q_f64(&src[i]);
            vst1q_f64(&dst[i], vmulq_f64(vs, vx));
        }
    }
#endif
    for (; i < n; i++)
        dst[i] = s * src[i];
}

void vec_scale_auto(size_t n, double s, const double *src, double *dst)
{
#if defined(__AVX512F__)
    vec_scale_avx512(n, s, src, dst);
#elif defined(__AVX__)
    vec_scale_avx2(n, s, src, dst);
#elif defined(__ARM_NEON)
    vec_scale_neon(n, s, src, dst);
#else
    for (size_t i = 0; i < n; i++)
        dst[i] = s * src[i];
#endif
}

void vec_saxpy_strip_mined(size_t n, float a,
                           const float *restrict x,
                           float *restrict y,
                           size_t vec_len)
{
    if (vec_len == 0) vec_len = VEC_FLOAT_LEN;
    if (vec_len == 0) {
        for (size_t i = 0; i < n; i++)
            y[i] += a * x[i];
        return;
    }
    size_t full = n - (n % vec_len);
    for (size_t i = 0; i < full; i += vec_len)
        for (size_t j = 0; j < vec_len; j++)
            y[i + j] += a * x[i + j];
    for (size_t i = full; i < n; i++)
        y[i] += a * x[i];
}

double vec_reduction_avx2(const double *x, size_t n)
{
    double result = 0.0;
    size_t i = 0;
#if defined(__AVX__)
    {
        __m256d vsum = _mm256_setzero_pd();
        size_t n4 = n - (n % 4);
        for (; i < n4; i += 4)
            vsum = _mm256_add_pd(vsum, _mm256_loadu_pd(&x[i]));
        double buf[4];
        _mm256_storeu_pd(buf, vsum);
        result += buf[0] + buf[1] + buf[2] + buf[3];
    }
#endif
    for (; i < n; i++)
        result += x[i];
    return result;
}

double vec_reduction_avx512(const double *x, size_t n)
{
    double result = 0.0;
    size_t i = 0;
#if defined(__AVX512F__)
    {
        __m512d vsum = _mm512_setzero_pd();
        size_t n8 = n - (n % 8);
        for (; i < n8; i += 8)
            vsum = _mm512_add_pd(vsum, _mm512_loadu_pd(&x[i]));
        result += _mm512_reduce_add_pd(vsum);
    }
#endif
    for (; i < n; i++)
        result += x[i];
    return result;
}

double vec_reduction_auto(const double *x, size_t n)
{
#if defined(__AVX512F__)
    return vec_reduction_avx512(x, n);
#elif defined(__AVX__)
    return vec_reduction_avx2(x, n);
#else
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += x[i];
    return sum;
#endif
}

void vec_gather_scatter_demo(const double *restrict idx,
                              const double *restrict src,
                              double *restrict dst,
                              size_t n)
{
    for (size_t i = 0; i < n; i++) {
        size_t pos = (size_t)idx[i];
        dst[i] = src[pos];
    }
}

double vec_horizontal_sum_avx2(const double *x, size_t n)
{
    return vec_reduction_avx2(x, n);
}

void vec_fma_avx2(const double *a, const double *b,
                  const double *c, double *d, size_t n)
{
    size_t i = 0;
#if defined(__AVX__)
    {
        size_t n4 = n - (n % 4);
        for (; i < n4; i += 4) {
            __m256d va = _mm256_loadu_pd(&a[i]);
            __m256d vb = _mm256_loadu_pd(&b[i]);
            __m256d vc = _mm256_loadu_pd(&c[i]);
            _mm256_storeu_pd(&d[i], _mm256_fmadd_pd(va, vb, vc));
        }
    }
#endif
    for (; i < n; i++)
        d[i] = a[i] * b[i] + c[i];
}

void vec_fma_avx512(const double *a, const double *b,
                    const double *c, double *d, size_t n)
{
    size_t i = 0;
#if defined(__AVX512F__)
    {
        size_t n8 = n - (n % 8);
        for (; i < n8; i += 8) {
            __m512d va = _mm512_loadu_pd(&a[i]);
            __m512d vb = _mm512_loadu_pd(&b[i]);
            __m512d vc = _mm512_loadu_pd(&c[i]);
            _mm512_storeu_pd(&d[i], _mm512_fmadd_pd(va, vb, vc));
        }
    }
#endif
    for (; i < n; i++)
        d[i] = a[i] * b[i] + c[i];
}

void vec_mat4_mul_avx2(const double *a, const double *b, double *c)
{
    (void)a; (void)b; (void)c;
}

void vec_mat4_mul_avx512(const double *a, const double *b, double *c)
{
    (void)a; (void)b; (void)c;
}

void *vec_aligned_malloc(size_t size, size_t alignment)
{
    void *p = NULL;
#ifdef _WIN32
    p = _aligned_malloc(size, alignment);
#else
    int ret = posix_memalign(&p, alignment, size);
    if (ret != 0) p = NULL;
#endif
    return p;
}

size_t vec_strip_size(size_t n, size_t vec_len,
                      size_t *full_vecs, size_t *remainder)
{
    size_t fv = n / vec_len;
    size_t rem = n % vec_len;
    if (full_vecs) *full_vecs = fv;
    if (remainder) *remainder = rem;
    return fv;
}

double *vec_aligned_alloc(size_t n)
{
    return (double *)vec_aligned_malloc(n * sizeof(double), VEC_ALIGN);
}

const char *vec_isa_detect(void)
{
#if defined(__AVX512F__)
    return "AVX-512";
#elif defined(__AVX2__)
    return "AVX2";
#elif defined(__AVX__)
    return "AVX";
#elif defined(__SSE2__)
    return "SSE2";
#elif defined(__ARM_NEON)
    return "NEON";
#else
    return "Scalar";
#endif
}

size_t vec_width_bits(void)
{
    return VEC_WIDTH_BITS;
}
