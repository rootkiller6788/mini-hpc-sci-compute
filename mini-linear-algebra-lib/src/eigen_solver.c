#include "eigen_solver.h"
#include "blas_ops.h"
#include "lapack_decomp.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ── Power iteration ─────────────────────────────────────────── */

int power_iteration(int n, const double *A, int lda,
                    double *eigval, double *eigvec,
                    int max_iter, double tol)
{
    double *x = (double*)malloc(n * sizeof(double));
    double *y = (double*)malloc(n * sizeof(double));

    for (int i = 0; i < n; i++) x[i] = 1.0;
    double lambda_old = 0.0;

    for (int iter = 0; iter < max_iter; iter++) {
        double norm = blas_nrm2(n, x, 1);
        if (norm < 1e-14) break;
        for (int i = 0; i < n; i++) x[i] /= norm;

        for (int i = 0; i < n; i++) {
            y[i] = 0.0;
            for (int j = 0; j < n; j++)
                y[i] += A[i + j * lda] * x[j];
        }

        double lambda = 0.0;
        for (int i = 0; i < n; i++) lambda += x[i] * y[i];
        for (int i = 0; i < n; i++) x[i] = y[i];

        if (fabs(lambda - lambda_old) < tol * fabs(lambda)) {
            *eigval = lambda;
            for (int i = 0; i < n; i++) eigvec[i] = x[i] / blas_nrm2(n, x, 1);
            free(x); free(y);
            return iter + 1;
        }
        lambda_old = lambda;
    }

    *eigval = lambda_old;
    norm = blas_nrm2(n, x, 1);
    for (int i = 0; i < n; i++) eigvec[i] = (norm > 0) ? x[i] / norm : x[i];

    free(x); free(y);
    return max_iter;
}

/* ── Inverse iteration (shifted) ─────────────────────────────── */

int inverse_iteration(int n, const double *A, int lda,
                      double sigma,
                      double *eigval, double *eigvec,
                      int max_iter, double tol)
{
    double *Ashift = (double*)malloc(n * n * sizeof(double));
    double *x = (double*)malloc(n * sizeof(double));
    int *ipiv = (int*)malloc(n * sizeof(int));

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            Ashift[i + j * n] = A[i + j * lda];
    for (int i = 0; i < n; i++)
        Ashift[i + i * n] -= sigma;

    lu_getrf(n, n, Ashift, n, ipiv);

    for (int i = 0; i < n; i++) x[i] = 1.0;
    double lambda_old = sigma;

    for (int iter = 0; iter < max_iter; iter++) {
        double norm = blas_nrm2(n, x, 1);
        if (norm < 1e-14) break;
        for (int i = 0; i < n; i++) x[i] /= norm;

        double *y = (double*)malloc(n * sizeof(double));
        blas_copy(n, x, 1, y, 1);
        lu_getrs(n, 1, Ashift, n, ipiv, y, n, 0);

        double lambda = sigma + 1.0 / blas_dot(n, x, 1, y, 1);
        for (int i = 0; i < n; i++) x[i] = y[i];

        free(y);
        if (fabs(lambda - lambda_old) < tol * fabs(lambda)) {
            *eigval = lambda;
            for (int i = 0; i < n; i++) eigvec[i] = x[i] / blas_nrm2(n, x, 1);
            free(Ashift); free(x); free(ipiv);
            return iter + 1;
        }
        lambda_old = lambda;
    }

    *eigval = lambda_old;
    norm = blas_nrm2(n, x, 1);
    for (int i = 0; i < n; i++) eigvec[i] = (norm > 0) ? x[i] / norm : x[i];

    free(Ashift); free(x); free(ipiv);
    return max_iter;
}

/* ── QR algorithm: Francis implicit double-shift ─────────────── */

static void qr_wilkinson_shift(int n, double *H, int ldh, double *sr, double *si)
{
    double a = H[n-2 + (n-2) * ldh];
    double b = H[n-2 + (n-1) * ldh];
    double c = H[n-1 + (n-2) * ldh];
    double d = H[n-1 + (n-1) * ldh];
    double tr = a + d;
    double det = a * d - b * c;
    double disc = tr * tr - 4.0 * det;
    if (disc >= 0) {
        double r = sqrt(disc);
        double r1 = (tr + r) * 0.5;
        double r2 = (tr - r) * 0.5;
        if (fabs(r1 - d) < fabs(r2 - d)) { *sr = r1; *si = 0.0; }
        else                             { *sr = r2; *si = 0.0; }
    } else {
        *sr = tr * 0.5;
        *si = sqrt(-disc) * 0.5;
    }
}

int qr_algorithm_francis(int n, double *A, int lda,
                         double *eigvals_real, double *eigvals_imag)
{
    double *H = (double*)malloc(n * n * sizeof(double));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            H[i + j * n] = A[i + j * lda];

    int max_iter = 100;
    double tol = 1e-14;

    int k = n;
    while (k > 1) {
        int iter;
        for (iter = 0; iter < max_iter; iter++) {
            double sub = 0.0;
            for (int i = 0; i < k - 1; i++) sub += fabs(H[i+1 + i * n]);

            if (fabs(H[k-1 + (k-2) * n]) < tol * (fabs(H[k-2 + (k-2) * n]) + fabs(H[k-1 + (k-1) * n]))) {
                eigvals_real[k-1] = H[k-1 + (k-1) * n];
                eigvals_imag[k-1] = 0.0;
                k--;
                break;
            }

            double sr, si;
            qr_wilkinson_shift(k, H, n, &sr, &si);

            /* Implicit double-shift */
            double x = H[0 + 0*n] - sr; x = x * x + si * si;
            double y = H[1 + 0*n] * (H[0 + 0*n] + H[1 + 1*n] - 2.0 * sr);
            double z = H[1 + 0*n] * H[2 + 1*n];
            for (int j = 0; j < k - 2; j++) {
                double c, s, r;
                r = sqrt(x * x + y * y);
                if (r > tol) { c = x / r; s = y / r; }
                else         { c = 1.0; s = 0.0; }
                for (int col = j; col < k; col++) {
                    double tmp = c * H[j + col*n] + s * H[j+1 + col*n];
                    H[j+1 + col*n] = -s * H[j + col*n] + c * H[j+1 + col*n];
                    H[j + col*n] = tmp;
                }
                for (int row = 0; row <= j + 2 && row < k; row++) {
                    double tmp = c * H[row + j*n] + s * H[row + (j+1)*n];
                    H[row + (j+1)*n] = -s * H[row + j*n] + c * H[row + (j+1)*n];
                    H[row + j*n] = tmp;
                }
                x = H[j+1 + j*n];
                y = H[j+2 + j*n];
                if (j < k - 3) z = H[j+3 + j*n];
            }
        }
        if (iter == max_iter) break;
    }

    if (k == 1) {
        eigvals_real[0] = H[0];
        eigvals_imag[0] = 0.0;
    }

    free(H);
    return 0;
}

/* ── Arnoldi iteration ───────────────────────────────────────── */

int arnoldi_iteration(matvec_fn_t A, int n, int max_k,
                      double *H, int ldh, double *V, int ldv,
                      double *beta, void *ctx)
{
    for (int i = 0; i < n; i++) V[i] = 1.0;
    double v_norm = blas_nrm2(n, V, 1);
    *beta = v_norm;
    if (v_norm < 1e-14) { *beta = 0.0; return 0; }
    for (int i = 0; i < n; i++) V[i] /= v_norm;

    int k;
    for (k = 1; k <= max_k; k++) {
        double *w = V + k * ldv;
        A(V + (k - 1) * ldv, w, ctx);

        for (int i = 0; i < k; i++) {
            double *vi = V + i * ldv;
            H[i + (k-1) * ldh] = blas_dot(n, w, 1, vi, 1);
            blas_axpy(n, -H[i + (k-1) * ldh], vi, 1, w, 1);
        }

        if (k < max_k) {
            H[k + (k-1) * ldh] = blas_nrm2(n, w, 1);
            if (H[k + (k-1) * ldh] < 1e-14) { return k; }
            for (int i = 0; i < n; i++)
                V[i + k * ldv] = w[i] / H[k + (k-1) * ldh];
        }
    }
    return max_k;
}

/* ── Symmetric Lanczos ──────────────────────────────────────────*/

int lanczos_tridiag(matvec_fn_t A, int n, int max_k,
                    double *alpha, double *beta,
                    double *V, int ldv, void *ctx)
{
    for (int i = 0; i < n; i++) V[i] = 1.0;
    double v_norm = blas_nrm2(n, V, 1);
    if (v_norm < 1e-14) return 0;
    for (int i = 0; i < n; i++) V[i] /= v_norm;
    beta[0] = 0.0;

    int j;
    for (j = 0; j < max_k; j++) {
        double *vj = V + j * ldv;
        double *w = (double*)malloc(n * sizeof(double));

        A(vj, w, ctx);
        if (j > 0)
            blas_axpy(n, -beta[j], V + (j-1) * ldv, 1, w, 1);

        alpha[j] = blas_dot(n, vj, 1, w, 1);
        blas_axpy(n, -alpha[j], vj, 1, w, 1);

        if (j < max_k - 1) {
            beta[j+1] = blas_nrm2(n, w, 1);
            if (beta[j+1] < 1e-14) { free(w); return j + 1; }
            for (int i = 0; i < n; i++)
                V[i + (j+1) * ldv] = w[i] / beta[j+1];
        }
        free(w);
    }
    return max_k;
}

/* ── Golub-Kahan bidiagonalization ──────────────────────────────*/

int golub_kahan_bidiag(matvec_fn_t A, matvec_fn_t AT,
                       int m, int n,
                       double *alpha_gk, double *beta_gk,
                       double *U, int ldu,
                       double *V, int ldv,
                       void *ctx)
{
    double *u = (double*)malloc(m * sizeof(double));
    double *v = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < m; i++) u[i] = 1.0;

    double u_norm = blas_nrm2(m, u, 1);
    if (u_norm < 1e-14) { alpha_gk[0] = 0.0; free(u); free(v); return 0; }
    for (int i = 0; i < m; i++) { u[i] /= u_norm; U[i] = u[i]; }
    beta_gk[0] = 0.0;

    int k;
    int mn = (m < n) ? m : n;
    for (k = 0; k < mn; k++) {
        AT(u, v, ctx);
        if (k > 0)
            blas_axpy(n, -beta_gk[k], V + (k-1) * ldv, 1, v, 1);

        alpha_gk[k] = blas_nrm2(n, v, 1);
        if (alpha_gk[k] < 1e-14) { break; }
        for (int i = 0; i < n; i++) { v[i] /= alpha_gk[k]; V[i + k * ldv] = v[i]; }

        if (k < mn - 1) {
            A(v, u, ctx);
            blas_axpy(m, -alpha_gk[k], U + k * ldu, 1, u, 1);
            beta_gk[k+1] = blas_nrm2(m, u, 1);
            if (beta_gk[k+1] < 1e-14) { k++; break; }
            for (int i = 0; i < m; i++) { u[i] /= beta_gk[k+1]; U[i + (k+1) * ldu] = u[i]; }
        }
    }

    free(u); free(v);
    return k;
}

/* ── Spectrum slicing (Sturm sequence) ──────────────────────────*/

static int sturm_count(double *alpha_sturm, double *beta_sturm,
                       double sigma, int n)
{
    int count = 0;
    double d = alpha_sturm[0] - sigma;
    if (d < 0) count++;
    for (int i = 1; i < n; i++) {
        double denom = (fabs(d) > 1e-14) ? d : 1e-14;
        d = (alpha_sturm[i] - sigma) - beta_sturm[i] * beta_sturm[i] / denom;
        if (d < 0) count++;
    }
    return count;
}

int spectrum_slicing(matvec_fn_t A, int n,
                     double a, double b,
                     int *k_out, double *eigvals,
                     void *ctx)
{
    int max_k = n;
    double *alpha_sturm = (double*)malloc(n * sizeof(double));
    double *beta_sturm  = (double*)malloc(n * sizeof(double));
    double *V_sturm = (double*)malloc(n * n * sizeof(double));

    int k_lanczos = lanczos_tridiag(A, n, n, alpha_sturm, beta_sturm,
                                     V_sturm, n, ctx);

    int count_a = sturm_count(alpha_sturm, beta_sturm, a, k_lanczos);
    int count_b = sturm_count(alpha_sturm, beta_sturm, b, k_lanczos);
    *k_out = count_b - count_a;

    if (*k_out > 0) {
        for (int i = 0; i < *k_out && i + count_a < k_lanczos; i++)
            eigvals[i] = alpha_sturm[i + count_a];
    }

    free(alpha_sturm); free(beta_sturm); free(V_sturm);
    return 0;
}
