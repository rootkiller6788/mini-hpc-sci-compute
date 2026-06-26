#ifndef LAPACK_DECOMP_H
#define LAPACK_DECOMP_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── LU decomposition (getrf / getrs) ────────────────────────── */

int  lu_getrf(int m, int n, double *A, int lda, int *ipiv);

void lu_getrs(int n, int nrhs, const double *A, int lda,
              const int *ipiv, double *B, int ldb, int trans);

/* ── QR decomposition (Householder, compact WY) ──────────────── */

void qr_householder(int m, int n, double *A, int lda, double *tau);

void qr_form_q(int m, int n, const double *A, int lda,
               const double *tau, double *Q, int ldq);

void qr_mult_q(int m, int n, int k,
               const double *A, int lda, const double *tau,
               double *C, int ldc,
               int side, int trans);

/* ── Cholesky LLᵀ (symmetric positive definite) ──────────────── */

int cholesky_llt(int n, double *A, int lda, int uplo);

void cholesky_solve(int n, int nrhs, const double *A, int lda,
                    double *B, int ldb, int uplo);

/* ── SVD: Golub-Reinsch bidiagonalization → QR iteration ─────── */

int svd_golub_reinsch(int m, int n,
                      double *A, int lda,
                      double *S,
                      double *U, int ldu,
                      double *VT, int ldvt);

/* ── Symmetric eigenvalue (QR algorithm) ─────────────────────── */

int symm_eigen_qr(int n, double *A, int lda, double *W);

/* ── Condition number estimation (1-norm) ────────────────────── */

double cond_est_1norm(int n, const double *A, int lda,
                      const int *ipiv, double anorm);

#ifdef __cplusplus
}
#endif

#endif /* LAPACK_DECOMP_H */
