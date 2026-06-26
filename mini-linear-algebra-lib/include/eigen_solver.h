#ifndef EIGEN_SOLVER_H
#define EIGEN_SOLVER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Power iteration: dominant eigenvalue + eigenvector ──────── */

int power_iteration(int n, const double *A, int lda,
                    double *eigval, double *eigvec,
                    int max_iter, double tol);

/* ── Inverse iteration (shifted): eigenvalue closest to sigma ── */

int inverse_iteration(int n, const double *A, int lda,
                      double sigma,
                      double *eigval, double *eigvec,
                      int max_iter, double tol);

/* ── QR algorithm: Francis implicit double-shift ─────────────── */

int qr_algorithm_francis(int n, double *A, int lda,
                         double *eigvals_real, double *eigvals_imag);

/* ── Arnoldi iteration: upper Hessenberg reduction ───────────── */

typedef void (*matvec_fn_t)(const double *x, double *y, void *ctx);

int arnoldi_iteration(matvec_fn_t A, int n, int max_k,
                      double *H, int ldh, double *V, int ldv,
                      double *beta, void *ctx);

/* ── Symmetric Lanczos: tridiagonal reduction ────────────────── */

int lanczos_tridiag(matvec_fn_t A, int n, int max_k,
                    double *alpha, double *beta,
                    double *V, int ldv, void *ctx);

/* ── Golub-Kahan bidiagonalization (singular values) ─────────── */

int golub_kahan_bidiag(matvec_fn_t A, matvec_fn_t AT,
                       int m, int n,
                       double *alpha, double *beta,
                       double *U, int ldu,
                       double *V, int ldv,
                       void *ctx);

/* ── Spectrum slicing: divide-and-conquer for intervals ──────── */

int spectrum_slicing(matvec_fn_t A, int n,
                     double a, double b,
                     int *k_out, double *eigvals,
                     void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* EIGEN_SOLVER_H */
