#ifndef BLAS_OPS_H
#define BLAS_OPS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── BLAS level classification ───────────────────────────────── */
typedef enum { BLAS_LEVEL1, BLAS_LEVEL2, BLAS_LEVEL3 } blas_level_t;

/* ── Level-1: vector-vector ──────────────────────────────────── */

double blas_dot     (int n, const double *x, int incx,
                            const double *y, int incy);

void   blas_axpy    (int n, double alpha,
                     const double *x, int incx,
                     double *y, int incy);

double blas_nrm2    (int n, const double *x, int incx);

void   blas_scal    (int n, double alpha, double *x, int incx);

void   blas_copy    (int n, const double *x, int incx,
                     double *y, int incy);

/* ── Level-2: matrix-vector ──────────────────────────────────── */

void blas_gemv(int m, int n,
               double alpha, const double *A, int lda,
                             const double *x, int incx,
               double beta,        double *y, int incy);

void blas_ger (int m, int n,
               double alpha, const double *x, int incx,
                             const double *y, int incy,
                             double *A, int lda);

void blas_trsv(int n, const double *A, int lda,
               double *x, int incx, int uplo, int trans, int diag);

/* ── Level-3: matrix-matrix ──────────────────────────────────── */

void blas_gemm(int m, int n, int k,
               double alpha, const double *A, int lda,
                             const double *B, int ldb,
               double beta,        double *C, int ldc);

void blas_trsm(int m, int n,
               double alpha, const double *A, int lda,
               double *B, int ldb,
               int side, int uplo, int trans, int diag);

/* ── Tiled / packed GEMM (cache-blocked) ─────────────────────── */

void blas_gemm_tiled(int m, int n, int k,
                     double alpha, const double *A, int lda,
                                   const double *B, int ldb,
                     double beta,        double *C, int ldc,
                     int block_m, int block_n, int block_k);

void blas_pack_block(int rows, int cols,
                     const double *src, int lds,
                     double *dst, int ldd);

/* ── Micro-kernel (register-level) ───────────────────────────── */

void blas_gemm_micro_kernel(int k, double alpha,
                            const double *packed_a,
                            const double *packed_b,
                            double *C, int ldc);

#ifdef __cplusplus
}
#endif

#endif /* BLAS_OPS_H */
