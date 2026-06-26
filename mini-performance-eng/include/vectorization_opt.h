#ifndef VECTORIZATION_OPT_H
#define VECTORIZATION_OPT_H

#include <stddef.h>
#include <stdint.h>

#define VEC_ALIGN 64
#define VEC_ALIGNED __attribute__((aligned(VEC_ALIGN)))

#if defined(__AVX512F__)
  #define VEC_WIDTH_BITS  512
  #define VEC_WIDTH_BYTES 64
  #define VEC_DOUBLE_LEN  8
  #define VEC_FLOAT_LEN   16
#elif defined(__AVX__) || defined(__AVX2__)
  #define VEC_WIDTH_BITS  256
  #define VEC_WIDTH_BYTES 32
  #define VEC_DOUBLE_LEN  4
  #define VEC_FLOAT_LEN   8
#elif defined(__SSE__) || defined(__SSE2__)
  #define VEC_WIDTH_BITS  128
  #define VEC_WIDTH_BYTES 16
  #define VEC_DOUBLE_LEN  2
  #define VEC_FLOAT_LEN   4
#elif defined(__ARM_NEON)
  #define VEC_WIDTH_BITS  128
  #define VEC_WIDTH_BYTES 16
  #define VEC_DOUBLE_LEN  2
  #define VEC_FLOAT_LEN   4
#else
  #define VEC_WIDTH_BITS  0
  #define VEC_WIDTH_BYTES 0
  #define VEC_DOUBLE_LEN  0
  #define VEC_FLOAT_LEN   0
#endif

double *vec_alloc_aligned(size_t n);
void vec_free_aligned(double *p);

void vec_daxpy_scalar(size_t n, double a,
                      const double *x, double *y);

void vec_daxpy_avx2(size_t n, double a,
                    const double *x, double *y);

void vec_daxpy_avx512(size_t n, double a,
                      const double *x, double *y);

void vec_daxpy_auto(size_t n, double a,
                    const double *x, double *y);

double vec_dot_scalar(size_t n, const double *x, const double *y);

double vec_dot_avx2(size_t n, const double *x, const double *y);

double vec_dot_avx512(size_t n, const double *x, const double *y);

double vec_dot_neon(size_t n, const double *x, const double *y);

double vec_dot_auto(size_t n, const double *x, const double *y);

void vec_scale_avx2(size_t n, double s, const double *src, double *dst);

void vec_scale_avx512(size_t n, double s, const double *src, double *dst);

void vec_scale_neon(size_t n, double s, const double *src, double *dst);

void vec_scale_auto(size_t n, double s, const double *src, double *dst);

void vec_saxpy_strip_mined(size_t n, float a,
                           const float *restrict x,
                           float *restrict y,
                           size_t vec_len);

double vec_reduction_avx2(const double *x, size_t n);

double vec_reduction_avx512(const double *x, size_t n);

double vec_reduction_auto(const double *x, size_t n);

void vec_gather_scatter_demo(const double *restrict idx,
                              const double *restrict src,
                              double *restrict dst,
                              size_t n);

double vec_horizontal_sum_avx2(const double *x, size_t n);

void vec_fma_avx2(const double *a, const double *b,
                  const double *c, double *d, size_t n);

void vec_fma_avx512(const double *a, const double *b,
                    const double *c, double *d, size_t n);

void vec_mat4_mul_avx2(const double *a, const double *b, double *c);

void vec_mat4_mul_avx512(const double *a, const double *b, double *c);

void *vec_aligned_malloc(size_t size, size_t alignment);

size_t vec_strip_size(size_t n, size_t vec_len,
                      size_t *full_vecs, size_t *remainder);

double *vec_aligned_alloc(size_t n);

const char *vec_isa_detect(void);

size_t vec_width_bits(void);

#endif
