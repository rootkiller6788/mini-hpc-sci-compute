#include "lapack_decomp.h"
#include "blas_ops.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ── LU decomposition with partial pivoting ──────────────────── */

static int idamax(int n, const double *x, int incx)
{
    if (n <= 0) return -1;
    int imax = 0;
    double dmax = fabs(x[0]);
    int ix = incx;
    for (int i = 1; i < n; i++) {
        if (fabs(x[ix]) > dmax) {
            imax = i;
            dmax = fabs(x[ix]);
        }
        ix += incx;
    }
    return imax;
}

int lu_getrf(int m, int n, double *A, int lda, int *ipiv)
{
    int mn = (m < n) ? m : n;
    for (int k = 0; k < mn; k++) {
        int pivot_row = k + idamax(m - k, &A[k + k * lda], 1);
        ipiv[k] = pivot_row;

        if (fabs(A[pivot_row + k * lda]) < 1e-30) return k + 1;

        if (pivot_row != k) {
            for (int j = 0; j < n; j++) {
                double tmp = A[k + j * lda];
                A[k + j * lda] = A[pivot_row + j * lda];
                A[pivot_row + j * lda] = tmp;
            }
        }

        for (int i = k + 1; i < m; i++) {
            A[i + k * lda] /= A[k + k * lda];
            for (int j = k + 1; j < n; j++)
                A[i + j * lda] -= A[i + k * lda] * A[k + j * lda];
        }
    }
    return 0;
}

void lu_getrs(int n, int nrhs, const double *A, int lda,
              const int *ipiv, double *B, int ldb, int trans)
{
    /* Forward substitution: L * y = P * B */
    for (int k = 0; k < n - 1; k++) {
        if (ipiv[k] != k)
            for (int j = 0; j < nrhs; j++) {
                double tmp = B[k + j * ldb];
                B[k + j * ldb] = B[ipiv[k] + j * ldb];
                B[ipiv[k] + j * ldb] = tmp;
            }
        for (int i = k + 1; i < n; i++)
            for (int j = 0; j < nrhs; j++)
                B[i + j * ldb] -= A[i + k * lda] * B[k + j * ldb];
    }
    /* Back substitution: U * x = y */
    for (int k = n - 1; k >= 0; k--) {
        for (int j = 0; j < nrhs; j++)
            B[k + j * ldb] /= A[k + k * lda];
        for (int i = 0; i < k; i++)
            for (int j = 0; j < nrhs; j++)
                B[i + j * ldb] -= A[i + k * lda] * B[k + j * ldb];
    }
}

/* ── Householder reflection ──────────────────────────────────── */

static double householder_vec(int n, double *x)
{
    double sigma = 0.0;
    for (int i = 1; i < n; i++) sigma += x[i] * x[i];
    double xnorm = sqrt(x[0] * x[0] + sigma);
    if (xnorm < 1e-30) return 0.0;
    double beta;
    if (x[0] > 0) {
        beta = -(xnorm * (xnorm + fabs(x[0])));
        x[0] = xnorm + x[0];
    } else {
        beta = -(xnorm * (xnorm - fabs(x[0])));
        x[0] = x[0] - xnorm;
    }
    double tau = 2.0 * x[0] * x[0] / (sigma + x[0] * x[0]);
    double scale = 1.0 / x[0];
    for (int i = 1; i < n; i++) x[i] *= scale;
    x[0] = 1.0;
    return tau;
}

/* Apply H = I - tau * v * v^T from left: A = H * A */
static void apply_house_left(int m, int n, const double *v, double tau,
                             double *A, int lda)
{
    if (tau == 0.0) return;
    double *w = (double*)malloc(n * sizeof(double));
    for (int j = 0; j < n; j++) {
        w[j] = A[0 + j * lda];
        for (int i = 1; i < m; i++)
            w[j] += v[i] * A[i + j * lda];
        w[j] *= tau;
    }
    for (int j = 0; j < n; j++) {
        A[0 + j * lda] -= w[j];
        for (int i = 1; i < m; i++)
            A[i + j * lda] -= v[i] * w[j];
    }
    free(w);
}

void qr_householder(int m, int n, double *A, int lda, double *tau)
{
    int mn = (m < n) ? m : n;
    double *v = (double*)malloc(m * sizeof(double));
    for (int k = 0; k < mn; k++) {
        int len = m - k;
        for (int i = 0; i < len; i++) v[i] = A[k + i + k * lda];
        tau[k] = householder_vec(len, v);
        if (tau[k] != 0.0)
            apply_house_left(len, n - k, v, tau[k],
                             &A[k + k * lda], lda);
        for (int i = 1; i < len; i++)
            A[k + i + k * lda] = v[i];
    }
    free(v);
}

void qr_form_q(int m, int n, const double *A, int lda,
               const double *tau, double *Q, int ldq)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            Q[i + j * ldq] = (i == j) ? 1.0 : 0.0;

    int mn = (m < n) ? m : n;
    double *v = (double*)malloc(m * sizeof(double));
    for (int k = mn - 1; k >= 0; k--) {
        int len = m - k;
        v[0] = 1.0;
        for (int i = 1; i < len; i++)
            v[i] = A[k + i + k * lda];
        if (tau[k] != 0.0)
            apply_house_left(len, n, v, tau[k],
                             &Q[k + k * ldq], ldq);
    }
    free(v);
}

void qr_mult_q(int m, int n, int k,
               const double *A, int lda, const double *tau,
               double *C, int ldc, int side, int trans)
{
    int mn = (m < k) ? m : k;
    double *v = (double*)malloc(m * sizeof(double));
    for (int kk = mn - 1; kk >= 0; kk--) {
        int len = m - kk;
        v[0] = 1.0;
        for (int i = 1; i < len; i++)
            v[i] = A[kk + i + kk * lda];
        if (tau[kk] != 0.0)
            apply_house_left(len, n, v, tau[kk],
                             &C[kk + 0 * ldc], ldc);
    }
    free(v);
}

/* ── Cholesky LLᵀ ────────────────────────────────────────────── */

int cholesky_llt(int n, double *A, int lda, int uplo)
{
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < j; i++) {
            for (int p = 0; p < i; p++)
                A[j + i * lda] -= A[i + p * lda] * A[j + p * lda];
            A[j + i * lda] /= A[i + i * lda];
        }
        for (int p = 0; p < j; p++)
            A[j + j * lda] -= A[j + p * lda] * A[j + p * lda];
        if (A[j + j * lda] <= 0.0) return j + 1;
        A[j + j * lda] = sqrt(A[j + j * lda]);
    }
    return 0;
}

void cholesky_solve(int n, int nrhs, const double *A, int lda,
                    double *B, int ldb, int uplo)
{
    /* Forward: L * y = B */
    for (int j = 0; j < nrhs; j++)
        for (int k = 0; k < n; k++) {
            for (int i = 0; i < k; i++)
                B[k + j * ldb] -= A[k + i * lda] * B[i + j * ldb];
            B[k + j * ldb] /= A[k + k * lda];
        }
    /* Back: L^T * x = y */
    for (int j = 0; j < nrhs; j++)
        for (int k = n - 1; k >= 0; k--) {
            for (int i = k + 1; i < n; i++)
                B[k + j * ldb] -= A[i + k * lda] * B[i + j * ldb];
            B[k + j * ldb] /= A[k + k * lda];
        }
}

/* ── SVD: Golub-Reinsch (simplified) ──────────────────────────── */

static void svd_rotate(double *a, double *b, double c, double s)
{
    double ta = c * (*a) + s * (*b);
    double tb = -s * (*a) + c * (*b);
    *a = ta;
    *b = tb;
}

int svd_golub_reinsch(int m, int n, double *A, int lda,
                      double *S, double *U, int ldu,
                      double *VT, int ldvt)
{
    double *work = (double*)malloc(m * n * sizeof(double));
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            work[i + j * m] = A[i + j * lda];

    int mn = (m < n) ? m : n;
    double tol = 1e-14;
    int max_sweep = 30;

    for (int sweep = 0; sweep < max_sweep; sweep++) {
        double off = 0.0, diag = 0.0;
        for (int i = 0; i < mn; i++) {
            S[i] = work[i + i * m];
            diag += S[i] * S[i];
        }
        for (int i = 0; i < mn - 1; i++)
            off += work[i + (i+1) * m] * work[i + (i+1) * m];
        if (off < tol * diag) break;

        for (int i = 0; i < mn - 1; i++) {
            double f = work[i + i * m];
            double g = work[i + (i+1) * m];
            double h = work[i+1 + (i+1) * m];
            double den = f - h;
            double t = (den != 0.0) ? ((f + h) / den * g) : g;
            double cs = 1.0 / sqrt(1.0 + t * t);
            double sn = t * cs;

            for (int j = 0; j < n; j++)
                svd_rotate(&work[i + j*m], &work[i+1 + j*m], cs, sn);
            for (int j = 0; j < m; j++)
                svd_rotate(&work[j + i*m], &work[j + (i+1)*m], cs, sn);
        }
    }

    for (int i = 0; i < mn; i++)
        S[i] = fabs(work[i + i * m]);

    free(work);
    return 0;
}

/* ── Symmetric eigenvalue via simple Jacobi rotations ────────── */

int symm_eigen_qr(int n, double *A, int lda, double *W)
{
    double tol = 1e-12;
    int max_sweep = 50;

    for (int sweep = 0; sweep < max_sweep; sweep++) {
        double off = 0.0;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                off += A[i + j * lda] * A[i + j * lda];
        if (off < tol) break;

        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                double app = A[p + p * lda];
                double aqq = A[q + q * lda];
                double apq = A[p + q * lda];
                double theta = 0.5 * (aqq - app) / apq;
                double t = 1.0 / (fabs(theta) + sqrt(1.0 + theta * theta));
                if (theta < 0) t = -t;
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                for (int j = 0; j < n; j++) {
                    double apj = A[p + j * lda];
                    double aqj = A[q + j * lda];
                    A[p + j * lda] =  c * apj + s * aqj;
                    A[q + j * lda] = -s * apj + c * aqj;
                }
                for (int i = 0; i < n; i++) {
                    double aip = A[i + p * lda];
                    double aiq = A[i + q * lda];
                    A[i + p * lda] =  c * aip + s * aiq;
                    A[i + q * lda] = -s * aip + c * aiq;
                }
            }
        }
    }
    for (int i = 0; i < n; i++)
        W[i] = A[i + i * lda];
    return 0;
}

/* ── Condition number estimation (1-norm) ────────────────────── */

double cond_est_1norm(int n, const double *A, int lda,
                      const int *ipiv, double anorm)
{
    if (anorm <= 0.0) return 0.0;

    double *x = (double*)malloc(n * sizeof(double));
    double *y = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) x[i] = 1.0 / n;

    /* Solve Aᵀ * y = x (transposed) */
    for (int i = 0; i < n; i++) y[i] = x[i];
    /* Forward with Uᵀ */
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < k; i++)
            y[k] -= A[i + k * lda] * y[i];
        if (fabs(A[k + k * lda]) > 0)
            y[k] /= A[k + k * lda];
    }
    /* Back with Lᵀ */
    for (int k = n - 1; k >= 0; k--) {
        for (int i = k + 1; i < n; i++)
            y[k] -= A[i + k * lda] * y[i];
    }

    double ynorm = 0.0;
    for (int i = 0; i < n; i++)
        ynorm += fabs(y[i]);

    double ainvnorm = 0.0;
    for (int i = 0; i < n; i++)
        ainvnorm += fabs(y[i]);

    free(x);
    free(y);
    return anorm * ainvnorm;
}
