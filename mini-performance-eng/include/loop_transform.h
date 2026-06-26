#ifndef LOOP_TRANSFORM_H
#define LOOP_TRANSFORM_H

#include <stddef.h>
#include <stdint.h>

#define UNROLL4(code) do { code; code; code; code; } while (0)
#define UNROLL8(code) do { UNROLL4(code); UNROLL4(code); } while (0)

void loop_unroll_daxpy(size_t n, double a,
                       const double *x, double *y);

void loop_unroll_daxpy4(size_t n, double a,
                        const double *x, double *y);

void loop_unroll_daxpy8(size_t n, double a,
                        const double *x, double *y);

void loop_unroll_dot4(size_t n, const double *x, const double *y,
                      double *result);

void loop_unroll_dot8(size_t n, const double *x, const double *y,
                      double *result);

void loop_fusion_demo(const double *a, const double *b,
                      double *c, double *d, size_t n);

void loop_distribution_demo(const double *a, const double *b,
                             double *c, size_t n);

void matrix_transpose_loop_interchange(const double *src, double *dst,
                                        size_t rows, size_t cols);

void matrix_sum_rows_loop_interchange(const double *src, double *dst,
                                       size_t rows, size_t cols);

void matrix_sum_cols_loop_interchange(const double *src, double *dst,
                                       size_t rows, size_t cols);

double loop_invariant_motion_demo(const double *x, const double *y,
                                  size_t n, double alpha, double beta);

void strength_reduction_demo(const int *pos, int stride,
                             double *dest, size_t n);

void induction_var_opt_demo(double *x, size_t n, double factor);

void loop_peeling_demo(const double *src, double *dst,
                       size_t n, size_t align);

void loop_interchange_matmul(double *a, double *b, double *c,
                             int n, int order_type);

double loop_unroll_reduction(size_t n, const double *x, int unroll_factor);

void loop_fusion_2d_conv(const double *input, const double *kernel,
                          double *output,
                          int w, int h, int kw, int kh);

void loop_distribution_parallel(const double *a, double *b,
                                 double *c, size_t n);

void loop_peel_alignment(const double *src, double *dst,
                          size_t n, size_t byte_align);

double loop_accumulate_parallel(size_t n, const double *x,
                                int accumulators);

double strength_reduce_mul_to_add(double base, size_t n);

void loop_unswitching_demo(const double *x, double *y,
                            size_t n, int condition);

void loop_tiling_1d(const double *src, double *dst,
                     size_t n, size_t tile_size);

#endif
