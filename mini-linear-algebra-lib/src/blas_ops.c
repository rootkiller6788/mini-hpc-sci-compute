#include "blas_ops.h"
#include <math.h>
#include <string.h>

/* ── Level-1 ─────────────────────────────────────────────────── */

double blas_dot(int n, const double *x, int incx,
                       const double *y, int incy)
{
    double sum = 0.0;
    int ix = 0, iy = 0;
    for (int i = 0; i < n; i++) {
        sum += x[ix] * y[iy];
        ix += incx;
        iy += incy;
    }
    return sum;
}

void blas_axpy(int n, double alpha,
               const double *x, int incx,
               double *y, int incy)
{
    int ix = 0, iy = 0;
    for (int i = 0; i < n; i++) {
        y[iy] += alpha * x[ix];
        ix += incx;
        iy += incy;
    }
}

double blas_nrm2(int n, const double *x, int incx)
{
    double s = 0.0, ssq = 1.0;
    int ix = 0;
    for (int i = 0; i < n; i++) {
        if (x[ix] != 0.0) {
            double absxi = fabs(x[ix]);
            if (s < absxi) {
                ssq = 1.0 + ssq * (s / absxi) * (s / absxi);
                s = absxi;
            } else {
                ssq += (absxi / s) * (absxi / s);
            }
        }
        ix += incx;
    }
    return s * sqrt(ssq);
}

void blas_scal(int n, double alpha, double *x, int incx)
{
    int ix = 0;
    for (int i = 0; i < n; i++) {
        x[ix] *= alpha;
        ix += incx;
    }
}

void blas_copy(int n, const double *x, int incx, double *y, int incy)
{
    int ix = 0, iy = 0;
    for (int i = 0; i < n; i++) {
        y[iy] = x[ix];
        ix += incx;
        iy += incy;
    }
}

/* ── Level-2 ─────────────────────────────────────────────────── */

void blas_gemv(int m, int n,
               double alpha, const double *A, int lda,
                             const double *x, int incx,
               double beta,        double *y, int incy)
{
    int iy = 0;
    for (int i = 0; i < m; i++) {
        double dot = 0.0;
        int ix = 0;
        for (int j = 0; j < n; j++) {
            dot += A[i + j * lda] * x[ix];
            ix += incx;
        }
        y[iy] = beta * y[iy] + alpha * dot;
        iy += incy;
    }
}

void blas_ger(int m, int n,
              double alpha, const double *x, int incx,
                            const double *y, int incy,
                            double *A, int lda)
{
    int ix = 0;
    for (int i = 0; i < m; i++) {
        int iy = 0;
        for (int j = 0; j < n; j++) {
            A[i + j * lda] += alpha * x[ix] * y[iy];
            iy += incy;
        }
        ix += incx;
    }
}

void blas_trsv(int n, const double *A, int lda,
               double *x, int incx, int uplo, int trans, int diag)
{
    if (uplo == 0) {
        /* Lower triangular */
        for (int i = 0; i < n; i++) {
            int ix = 0;
            for (int j = 0; j < i; j++) {
                x[i * incx] -= A[i + j * lda] * x[ix];
                ix += incx;
            }
            if (diag == 0) x[i * incx] /= A[i + i * lda];
        }
    } else {
        /* Upper triangular */
        for (int i = n - 1; i >= 0; i--) {
            int ix = (i + 1) * incx;
            for (int j = i + 1; j < n; j++) {
                x[i * incx] -= A[i + j * lda] * x[ix];
                ix += incx;
            }
            if (diag == 0) x[i * incx] /= A[i + i * lda];
        }
    }
}

/* ── Level-3: GEMM (naive reference) ─────────────────────────── */

void blas_gemm(int m, int n, int k,
               double alpha, const double *A, int lda,
                             const double *B, int ldb,
               double beta,        double *C, int ldc)
{
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int p = 0; p < k; p++) {
                sum += A[i + p * lda] * B[p + j * ldb];
            }
            C[i + j * ldc] = beta * C[i + j * ldc] + alpha * sum;
        }
    }
}

void blas_trsm(int m, int n,
               double alpha, const double *A, int lda,
               double *B, int ldb,
               int side, int uplo, int trans, int diag)
{
    /* Left-side, lower, no-transpose case */
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) {
            double sum = 0.0;
            for (int p = 0; p < i; p++)
                sum += A[i + p * lda] * B[p + j * ldb];
            double d = diag ? 1.0 : A[i + i * lda];
            B[i + j * ldb] = (alpha * B[i + j * ldb] - sum) / d;
        }
    }
}

/* ── Tiled GEMM (cache-blocked) ──────────────────────────────── */

void blas_pack_block(int rows, int cols,
                     const double *src, int lds,
                     double *dst, int ldd)
{
    for (int j = 0; j < cols; j++)
        for (int i = 0; i < rows; i++)
            dst[i + j * ldd] = src[i + j * lds];
}

void blas_gemm_micro_kernel(int k, double alpha,
                            const double *packed_a,
                            const double *packed_b,
                            double *C, int ldc)
{
    /* 4x4 register-blocked micro-kernel */
    double c00 = C[0], c01 = C[ldc], c02 = C[2*ldc], c03 = C[3*ldc];
    double c10 = C[1], c11 = C[1+ldc], c12 = C[1+2*ldc], c13 = C[1+3*ldc];
    double c20 = C[2], c21 = C[2+ldc], c22 = C[2+2*ldc], c23 = C[2+3*ldc];
    double c30 = C[3], c31 = C[3+ldc], c32 = C[3+2*ldc], c33 = C[3+3*ldc];

    for (int p = 0; p < k; p++) {
        double a0 = packed_a[p * 4];
        double a1 = packed_a[p * 4 + 1];
        double a2 = packed_a[p * 4 + 2];
        double a3 = packed_a[p * 4 + 3];

        double b0 = packed_b[p * 4];
        double b1 = packed_b[p * 4 + 1];
        double b2 = packed_b[p * 4 + 2];
        double b3 = packed_b[p * 4 + 3];

        c00 += alpha * a0 * b0; c01 += alpha * a0 * b1;
        c02 += alpha * a0 * b2; c03 += alpha * a0 * b3;
        c10 += alpha * a1 * b0; c11 += alpha * a1 * b1;
        c12 += alpha * a1 * b2; c13 += alpha * a1 * b3;
        c20 += alpha * a2 * b0; c21 += alpha * a2 * b1;
        c22 += alpha * a2 * b2; c23 += alpha * a2 * b3;
        c30 += alpha * a3 * b0; c31 += alpha * a3 * b1;
        c32 += alpha * a3 * b2; c33 += alpha * a3 * b3;
    }

    C[0] = c00; C[ldc] = c01; C[2*ldc] = c02; C[3*ldc] = c03;
    C[1] = c10; C[1+ldc] = c11; C[1+2*ldc] = c12; C[1+3*ldc] = c13;
    C[2] = c20; C[2+ldc] = c21; C[2+2*ldc] = c22; C[2+3*ldc] = c23;
    C[3] = c30; C[3+ldc] = c31; C[3+2*ldc] = c32; C[3+3*ldc] = c33;
}

void blas_gemm_tiled(int m, int n, int k,
                     double alpha, const double *A, int lda,
                                   const double *B, int ldb,
                     double beta,        double *C, int ldc,
                     int block_m, int block_n, int block_k)
{
    if (block_m <= 0) block_m = 64;
    if (block_n <= 0) block_n = 64;
    if (block_k <= 0) block_k = 64;

    double *pack_a = (double*)malloc(block_m * block_k * sizeof(double));
    double *pack_b = (double*)malloc(block_k * block_n * sizeof(double));
    if (!pack_a || !pack_b) { free(pack_a); free(pack_b); return; }

    for (int j = 0; j < n; j += block_n) {
        int jb = (j + block_n > n) ? n - j : block_n;
        for (int i = 0; i < m; i += block_m) {
            int ib = (i + block_m > m) ? m - i : block_m;
            for (int jc = 0; jc < jb; jc++)
                for (int ic = 0; ic < ib; ic++)
                    C[(i+ic) + (j+jc)*ldc] *= beta;
            for (int p = 0; p < k; p += block_k) {
                int pb = (p + block_k > k) ? k - p : block_k;
                blas_pack_block(ib, pb, &A[i + p*lda], lda, pack_a, ib);
                blas_pack_block(pb, jb, &B[p + j*ldb], ldb, pack_b, pb);
                for (int jc = 0; jc < jb; jc++)
                    for (int ic = 0; ic < ib; ic++) {
                        double sum = 0.0;
                        for (int pc = 0; pc < pb; pc++)
                            sum += pack_a[ic + pc*ib] * pack_b[pc + jc*pb];
                        C[(i+ic) + (j+jc)*ldc] += alpha * sum;
                    }
            }
        }
    }
    free(pack_a);
    free(pack_b);
}
