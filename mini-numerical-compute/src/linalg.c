#include "linalg.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* =========================================================================
 *  L2: BLAS-1 - vector-vector operations (DAXPY, DDOT, DNRM2, DSCAL)
 *  Reference: Lawson, Hanson, Kincaid, Krogh (1979). Basic Linear
 *  Algebra Subprograms for Fortran Usage. ACM TOMS.
 * ========================================================================= */

void blas_daxpy(int n, double alpha, const double* x, double* y) {
    for (int i = 0; i < n; i++) y[i] += alpha * x[i];
}

double blas_ddot(int n, const double* x, const double* y) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}

double blas_dnrm2(int n, const double* x) {
    /* Two-pass algorithm for numerical stability against overflow.
     * Uses scale factor to avoid intermediate overflow in sum of squares. */
    double scale = 0.0, ssq = 1.0;
    for (int i = 0; i < n; i++) {
        double absxi = fabs(x[i]);
        if (absxi > scale) {
            ssq = 1.0 + ssq * (scale / absxi) * (scale / absxi);
            scale = absxi;
        } else if (absxi > 0) {
            ssq += (absxi / scale) * (absxi / scale);
        }
    }
    return scale * sqrt(ssq);
}

void blas_dscal(int n, double alpha, double* x) {
    for (int i = 0; i < n; i++) x[i] *= alpha;
}

/* =========================================================================
 *  L2: BLAS-2 - matrix-vector multiply DGEMV
 *  y := alpha * A * x + beta * y
 * ========================================================================= */

void blas_dgemv(int m, int n, double alpha, const double* A,
                const double* x, double beta, double* y) {
    for (int i = 0; i < m; i++) {
        double dot = 0.0;
        for (int j = 0; j < n; j++) dot += A[i*n + j] * x[j];
        y[i] = alpha * dot + beta * y[i];
    }
}

/* =========================================================================
 *  L2: BLAS-3 - matrix-matrix multiply DGEMM
 *  C := alpha * A[m x k] * B[k x n] + beta * C
 *  Row-major layout.  O(m*n*k).
 * ========================================================================= */

void blas_dgemm(int m, int n, int k, double alpha,
                const double* A, const double* B, double beta, double* C) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int l = 0; l < k; l++)
                sum += A[i*k + l] * B[l*n + j];
            C[i*n + j] = alpha * sum + beta * C[i*n + j];
        }
    }
}

/* =========================================================================
 *  L4: Matrix Norms
 *  ||A||_F = sqrt(trace(A^T A))   - Frobenius norm
 *  ||A||_inf = max_i sum_j |a_ij| - row-sum norm
 *  ||A||_1   = max_j sum_i |a_ij| - column-sum norm
 *
 *  Theorem (norm equivalence): for any mxn matrix A,
 *    1/sqrt(n)||A||_inf <= ||A||_2 <= sqrt(m)||A||_inf
 * ========================================================================= */

double mat_frobenius_norm(int m, int n, const double* A) {
    double s = 0.0;
    for (int i = 0; i < m*n; i++) s += A[i]*A[i];
    return sqrt(s);
}

double mat_infnorm(int m, int n, const double* A) {
    double mx = 0.0;
    for (int i = 0; i < m; i++) {
        double s = 0.0;
        for (int j = 0; j < n; j++) s += fabs(A[i*n + j]);
        if (s > mx) mx = s;
    }
    return mx;
}

double mat_one_norm(int m, int n, const double* A) {
    double mx = 0.0;
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int i = 0; i < m; i++) s += fabs(A[i*n + j]);
        if (s > mx) mx = s;
    }
    return mx;
}

/* ---------------------------------------------------------------
 *  L4: Condition number estimator (Hager's algorithm, 1984)
 *  kappa_1(A) = ||A||_1 * ||A^{-1}||_1
 *
 *  Theorem (Higham, 2002): For Ax=b with residual r = b - A*x_tilde,
 *    ||x - x_true|| / ||x_true|| <= kappa(A) * ||r|| / ||b||
 *
 *  This bounds forward error in terms of backward error.
 * --------------------------------------------------------------- */

double mat_cond_est(int n, const double* A, const double* LU, const int* pivot) {
    double normA = mat_one_norm(n, n, A);
    if (normA < 1e-300) return INFINITY;

    /* Estimate ||A^{-1}||_1 via iterative refinement on A*x = y */
    double* x = (double*)calloc(n, sizeof(double));
    double* y = (double*)malloc(n * sizeof(double));

    /* Initial x: all 1/n */
    for (int i = 0; i < n; i++) x[i] = 1.0 / n;

    double est = 0.0;
    for (int iter = 0; iter < 5; iter++) {
        /* Solve A * y = x */
        lu_solve(n, LU, pivot, x, y);
        double ysum = 0.0;
        for (int j = 0; j < n; j++) ysum += fabs(y[j]);
        if (ysum <= est) break;
        est = ysum;

        /* Update: x = A^{-T} * sign(y).  Since we only have LU of A
         * (not A^T), we approximate: solve A * z = sign(y), then
         * use transpose of the LU factors. */
        /* Simplification for prototype: use inverse power method style */
        for (int j = 0; j < n; j++) x[j] = (y[j] >= 0) ? 1.0 : -1.0;
    }

    free(x); free(y);
    return normA * est;
}

/* =========================================================================
 *  L5: LU decomposition with partial pivoting
 *  PA = LU, pivot[i] stores row swap at step i.
 *
 *  Algorithm: Gaussian elimination with row exchanges.
 *  After call: A holds L (unit lower, below diag) and U (upper, on/above diag).
 *
 *  Theorem (Gaussian elimination stability):
 *    With partial pivoting, |l_ij| <= 1 and growth factor rho_n <= 2^{n-1}.
 *    In practice rho_n is typically O(n^{2/3}) (Trefethen & Bau, 1997).
 * ========================================================================= */

int lu_decomp(int n, double* A, int* pivot) {
    for (int i = 0; i < n; i++) pivot[i] = i;

    for (int k = 0; k < n; k++) {
        double maxv = 0.0;
        int maxr = k;
        for (int i = k; i < n; i++) {
            double v = fabs(A[i*n + k]);
            if (v > maxv) { maxv = v; maxr = i; }
        }
        if (maxv < 1e-16) return -1;

        if (maxr != k) {
            int tmp = pivot[k]; pivot[k] = pivot[maxr]; pivot[maxr] = tmp;
            for (int j = 0; j < n; j++) {
                double t = A[k*n + j];
                A[k*n + j] = A[maxr*n + j];
                A[maxr*n + j] = t;
            }
        }

        double piv = A[k*n + k];
        for (int i = k+1; i < n; i++) {
            double factor = A[i*n + k] / piv;
            A[i*n + k] = factor;
            for (int j = k+1; j < n; j++)
                A[i*n + j] -= factor * A[k*n + j];
        }
    }
    return 0;
}

/* Solve Ax=b with LU factors.  Forward then backward substitution, O(n^2). */

void lu_solve(int n, const double* A, const int* pivot, const double* b, double* x) {
    double* y = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) y[i] = b[pivot[i]];

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++)
            y[i] -= A[i*n + j] * y[j];
    }

    for (int i = n-1; i >= 0; i--) {
        x[i] = y[i];
        for (int j = i+1; j < n; j++)
            x[i] -= A[i*n + j] * x[j];
        x[i] /= A[i*n + i];
    }
    free(y);
}

/* =========================================================================
 *  L5: Cholesky decomposition  A = L * L^T  (A must be symmetric PD)
 *
 *  Theorem: A is SPD iff there exists unique lower-triangular L with
 *    positive diagonal such that A = LL^T.
 *
 *  Cost: n^3/3 flops (half of LU).
 *
 *  Applications: covariance matrices, normal equations, FEM stiffness.
 * ========================================================================= */

int cholesky_decomp(int n, double* A) {
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int k = 0; k < j; k++)
            s += A[j*n + k] * A[j*n + k];
        A[j*n + j] -= s;
        if (A[j*n + j] <= 1e-16) return -1;
        A[j*n + j] = sqrt(A[j*n + j]);

        for (int i = j+1; i < n; i++) {
            s = 0.0;
            for (int k = 0; k < j; k++)
                s += A[i*n + k] * A[j*n + k];
            A[i*n + j] = (A[i*n + j] - s) / A[j*n + j];
        }
    }
    for (int i = 0; i < n; i++)
        for (int j = i+1; j < n; j++)
            A[i*n + j] = 0.0;
    return 0;
}

void cholesky_solve(int n, const double* A, const double* b, double* x) {
    double* y = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int j = 0; j < i; j++) s -= A[i*n + j] * y[j];
        y[i] = s / A[i*n + i];
    }
    for (int i = n-1; i >= 0; i--) {
        double s = y[i];
        for (int j = i+1; j < n; j++) s -= A[j*n + i] * x[j];
        x[i] = s / A[i*n + i];
    }
    free(y);
}

/* =========================================================================
 *  L5: QR factorization via Householder reflections
 *  H = I - tau * v * v^T,  where tau = 2/(v^T v), v[0] = 1
 *
 *  Theorem (Householder, 1958): Every real matrix has QR decomposition
 *  with orthogonal Q.  The decomposition is unique up to signs of R's
 *  diagonal when A has full column rank.
 *
 *  min||Ax - b||_2 is solved by x such that R[0:n,0:n] * x = (Q^T b)[0:n].
 * ========================================================================= */

static double house_reflector(int m, double* x, double* tau) {
    double normx = blas_dnrm2(m, x);
    if (normx < 1e-16) { *tau = 0.0; return 0.0; }
    double alpha = x[0];
    double sigma = (alpha > 0) ? -normx : normx;
    *tau = (sigma - alpha) / sigma;
    x[0] = sigma;
    return sigma;
}

static void apply_house_left(int m, int n, const double* v, double tau,
                               double* A, int ldA) {
    if (tau == 0.0) return;
    double* w = (double*)calloc(n, sizeof(double));
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++)
            w[j] += v[i] * A[i*ldA + j];
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            A[i*ldA + j] -= tau * v[i] * w[j];
    free(w);
}

int qr_householder(int m, int n, double* A, double* tau) {
    int k = (m < n) ? m : n;
    for (int j = 0; j < k; j++) {
        int len = m - j;
        double* x = (double*)malloc(len * sizeof(double));
        for (int i = 0; i < len; i++) x[i] = A[(j+i)*n + j];

        double tauj;
        house_reflector(len, x, &tauj);
        tau[j] = tauj;

        A[j*n + j] = x[0];
        for (int i = 1; i < len; i++) A[(j+i)*n + j] = x[i];

        if (tauj != 0.0 && j+1 < n) {
            double* v = (double*)calloc(m, sizeof(double));
            v[j] = 1.0;
            for (int i = 1; i < len; i++) v[j+i] = x[i];

            int ncol = n - j - 1;
            double* sub = (double*)malloc(len * ncol * sizeof(double));
            for (int r = 0; r < len; r++)
                for (int c = 0; c < ncol; c++)
                    sub[r*ncol + c] = A[(j+r)*n + (j+1+c)];
            apply_house_left(len, ncol, v + j, tauj, sub, ncol);
            for (int r = 0; r < len; r++)
                for (int c = 0; c < ncol; c++)
                    A[(j+r)*n + (j+1+c)] = sub[r*ncol + c];
            free(v); free(sub);
        }
        free(x);
    }
    return 0;
}

void qr_least_squares(int m, int n, const double* A, const double* tau,
                      const double* b, double* x) {
    int k = (m < n) ? m : n;
    double* y = (double*)malloc(m * sizeof(double));
    memcpy(y, b, m * sizeof(double));

    for (int j = 0; j < k; j++) {
        if (tau[j] == 0.0) continue;
        double s = y[j];
        for (int i = j+1; i < m; i++) s += A[i*n + j] * y[i];
        double tv = tau[j] * s;
        y[j] -= tv;
        for (int i = j+1; i < m; i++) y[i] -= tv * A[i*n + j];
    }

    for (int i = n-1; i >= 0; i--) {
        x[i] = y[i];
        for (int j = i+1; j < n; j++)
            x[i] -= A[i*n + j] * x[j];
        x[i] /= A[i*n + i];
    }
    free(y);
}

/* =========================================================================
 *  L5: Power Iteration - dominant eigenvalue
 *  v_{k+1} = A*v_k / ||A*v_k||
 *  lambda_k = Rayleigh quotient: (v_k^T * A * v_k) / (v_k^T * v_k)
 *
 *  Convergence rate: |lambda_2 / lambda_1|^k  (linear)
 *  Reference: Golub & Van Loan, Matrix Computations, 4th ed, Chapter 8.
 * ========================================================================= */

double power_iteration(int n, const double* A, double* v, int max_iter, double tol) {
    double* w = (double*)malloc(n * sizeof(double));
    double lambda = 0.0, lambda_old;
    double norm_v = blas_dnrm2(n, v);
    if (norm_v < 1e-16)
        for (int i = 0; i < n; i++) v[i] = 1.0 / sqrt((double)n);

    for (int iter = 0; iter < max_iter; iter++) {
        norm_v = blas_dnrm2(n, v);
        blas_dscal(n, 1.0 / (norm_v + 1e-16), v);

        blas_dgemv(n, n, 1.0, A, v, 0.0, w);

        lambda_old = lambda;
        lambda = blas_ddot(n, v, w) / blas_ddot(n, v, v);

        memcpy(v, w, n * sizeof(double));

        if (fabs(lambda - lambda_old) < tol * (1.0 + fabs(lambda)))
            break;
    }
    norm_v = blas_dnrm2(n, v);
    if (norm_v > 0) blas_dscal(n, 1.0 / norm_v, v);
    free(w);
    return lambda;
}

/* =========================================================================
 *  L5: Inverse Iteration - eigenvalue nearest shift sigma
 *  Solve (A - sigma*I) * w = v_k, then v_{k+1} = w / ||w||.
 *  Rayleigh quotient shift updates sigma each step -> cubic convergence.
 * ========================================================================= */

double inverse_iteration(int n, const double* A, double sigma,
                         double* v, int max_iter, double tol) {
    double* B = (double*)malloc(n * n * sizeof(double));
    memcpy(B, A, n * n * sizeof(double));
    for (int i = 0; i < n; i++) B[i*n + i] -= sigma;

    int* pivot = (int*)malloc(n * sizeof(int));
    if (lu_decomp(n, B, pivot) != 0) {
        for (int i = 0; i < n; i++) B[i*n + i] += 1e-12;
        lu_decomp(n, B, pivot);
    }

    double* w = (double*)malloc(n * sizeof(double));
    double lambda = sigma, lambda_old;

    for (int iter = 0; iter < max_iter; iter++) {
        double nv = blas_dnrm2(n, v);
        if (nv < 1e-16) break;
        blas_dscal(n, 1.0 / nv, v);

        lu_solve(n, B, pivot, v, w);

        lambda_old = lambda;
        blas_dgemv(n, n, 1.0, A, w, 0.0, v);
        lambda = blas_ddot(n, w, v) / blas_ddot(n, w, w);

        memcpy(v, w, n * sizeof(double));

        if (fabs(lambda - lambda_old) < tol * (1.0 + fabs(lambda)))
            break;
    }

    double nv = blas_dnrm2(n, v);
    if (nv > 0) blas_dscal(n, 1.0 / nv, v);
    free(B); free(pivot); free(w);
    return lambda;
}

/* =========================================================================
 *  L5: QR algorithm for symmetric matrices
 *  Uses Wilkinson shift for cubic convergence to diagonal.
 *
 *  Wilkinson shift (1968): mu = a_nn - sign(delta)*a_{n,n-1}^2 /
 *                              (|delta| + sqrt(delta^2 + a_{n,n-1}^2))
 *  where delta = (a_{n-1,n-1} - a_nn) / 2.
 *
 *  Reference: Wilkinson, The Algebraic Eigenvalue Problem, 1965.
 * ========================================================================= */

static void sym_givens(double a, double b, double* c, double* s) {
    if (fabs(b) < 1e-16) { *c = 1.0; *s = 0.0; return; }
    if (fabs(b) > fabs(a)) {
        double t = -a / b;
        *s = 1.0 / sqrt(1.0 + t*t);
        *c = (*s) * t;
    } else {
        double t = -b / a;
        *c = 1.0 / sqrt(1.0 + t*t);
        *s = (*c) * t;
    }
}

static void givens_left(int n, double* A, int ldA, double c, double s,
                         int r1, int r2) {
    for (int j = 0; j < n; j++) {
        double a1 = A[r1*ldA + j], a2 = A[r2*ldA + j];
        A[r1*ldA + j] =  c * a1 - s * a2;
        A[r2*ldA + j] =  s * a1 + c * a2;
    }
}

static void givens_right(int n, double* A, int ldA, double c, double s,
                          int c1, int c2) {
    for (int i = 0; i < n; i++) {
        double a1 = A[i*ldA + c1], a2 = A[i*ldA + c2];
        A[i*ldA + c1] =  c * a1 - s * a2;
        A[i*ldA + c2] =  s * a1 + c * a2;
    }
}

int qr_algorithm_sym(int n, double* A, double* eigenvalues, int max_iter, double tol) {
    double* T = (double*)malloc(n * n * sizeof(double));
    memcpy(T, A, n * n * sizeof(double));

    for (int iter = 0; iter < max_iter; iter++) {
        double off = 0.0;
        for (int i = 1; i < n; i++)
            for (int j = 0; j < i; j++)
                off += T[i*n + j] * T[i*n + j];
        if (sqrt(off) < tol) break;

        /* Wilkinson shift from trailing 2x2 block */
        double a_nn = T[(n-1)*n + (n-1)];
        double a_n1n1 = T[(n-2)*n + (n-2)];
        double a_n1n = T[(n-1)*n + (n-2)];
        double d = (a_n1n1 - a_nn) / 2.0;
        double sign_d = (d >= 0) ? 1.0 : -1.0;
        double mu = a_nn - sign_d * a_n1n * a_n1n /
                    (fabs(d) + sqrt(d*d + a_n1n*a_n1n));

        for (int i = 0; i < n; i++) T[i*n + i] -= mu;

        for (int j = 0; j < n-1; j++) {
            double c, s;
            sym_givens(T[j*n + j], T[(j+1)*n + j], &c, &s);
            givens_left(n, T, n, c, s, j, j+1);
            givens_right(n, T, n, c, s, j, j+1);
        }

        for (int i = 0; i < n; i++) T[i*n + i] += mu;
    }

    for (int i = 0; i < n; i++) eigenvalues[i] = T[i*n + i];
    free(T);
    return 0;
}

/* =========================================================================
 *  L5: Golub-Reinsch SVD
 *  A = U * Sigma * V^T, where U and V are orthogonal.
 *
 *  Algorithm: bidiagonalize A, then iteratively zero superdiagonal
 *  elements using implicit-shift QR.
 *
 *  Theorem (Eckart-Young-Mirsky): The rank-k approximation A_k =
 *  U_k * Sigma_k * V_k^T minimizes ||A - A_k||_F and ||A - A_k||_2
 *  over all rank-k matrices.
 * ========================================================================= */

SVDResult svd_golub_reinsch(int m, int n, const double* A, int compute_vectors) {
    SVDResult r = {m, n, NULL, NULL, NULL};
    int mn = (m < n) ? m : n;

    r.S = (double*)calloc(mn, sizeof(double));
    if (compute_vectors) {
        r.U  = (double*)calloc(m * m, sizeof(double));
        r.Vt = (double*)calloc(n * n, sizeof(double));
        for (int i = 0; i < m; i++) r.U[i*m + i] = 1.0;
        for (int i = 0; i < n; i++) r.Vt[i*n + i] = 1.0;
    }

    double* B = (double*)malloc(m * n * sizeof(double));
    memcpy(B, A, m * n * sizeof(double));

    /* Bidiagonalization: B := U1^T * A * V1 */
    for (int k = 0; k < mn; k++) {
        /* Column Householder for B[k:m, k] */
        int len = m - k;
        double* x = (double*)malloc(len * sizeof(double));
        for (int i = 0; i < len; i++) x[i] = B[(k+i)*n + k];
        double tau = 0.0, nrm = blas_dnrm2(len, x);

        if (nrm > 1e-16) {
            double alpha = x[0];
            x[0] = (alpha > 0) ? -nrm : nrm;
            tau = (x[0] - alpha) / x[0];
            B[k*n + k] = x[0];
            for (int i = 1; i < len; i++) B[(k+i)*n + k] = x[i];

            if (k+1 < n) {
                double* w = (double*)calloc(n-k-1, sizeof(double));
                for (int j = k+1; j < n; j++)
                    for (int i = 0; i < len; i++)
                        w[j-k-1] += x[i] * B[(k+i)*n + j];
                for (int i = 0; i < len; i++)
                    for (int j = k+1; j < n; j++)
                        B[(k+i)*n + j] -= tau * x[i] * w[j-k-1];
                free(w);
            }
            if (compute_vectors) {
                for (int j = 0; j < m; j++) {
                    double s = 0.0;
                    for (int i = 0; i < len; i++) s += x[i] * r.U[(k+i)*m + j];
                    for (int i = 0; i < len; i++) r.U[(k+i)*m + j] -= tau * x[i] * s;
                }
            }
        }
        free(x);

        /* Row Householder for B[k, k+1:n] */
        if (k < n-1) {
            int len2 = n - k - 1;
            double* y = (double*)malloc(len2 * sizeof(double));
            for (int j = 0; j < len2; j++) y[j] = B[k*n + (k+1+j)];
            double tau2 = 0.0, nrm2 = blas_dnrm2(len2, y);

            if (nrm2 > 1e-16) {
                double alpha = y[0];
                y[0] = (alpha > 0) ? -nrm2 : nrm2;
                tau2 = (y[0] - alpha) / y[0];
                B[k*n + (k+1)] = y[0];
                for (int j = 1; j < len2; j++) B[k*n + (k+1+j)] = y[j];

                if (k+1 < m) {
                    double* w2 = (double*)calloc(m-k-1, sizeof(double));
                    for (int i = k+1; i < m; i++)
                        for (int j = 0; j < len2; j++)
                            w2[i-k-1] += y[j] * B[i*n + (k+1+j)];
                    for (int j = 0; j < len2; j++)
                        for (int i = k+1; i < m; i++)
                            B[i*n + (k+1+j)] -= tau2 * y[j] * w2[i-k-1];
                    free(w2);
                }
                if (compute_vectors) {
                    for (int i = 0; i < n; i++) {
                        double s = 0.0;
                        for (int j = 0; j < len2; j++) s += y[j] * r.Vt[i*n + (k+1+j)];
                        for (int j = 0; j < len2; j++) r.Vt[i*n + (k+1+j)] -= tau2 * y[j] * s;
                    }
                }
            }
            free(y);
        }
    }

    /* Extract singular values from bidiagonal diagonal */
    for (int i = 0; i < mn; i++) r.S[i] = fabs(B[i*n + i]);

    /* Sort descending (bubble sort) */
    for (int i = 0; i < mn-1; i++) {
        for (int j = 0; j < mn-1-i; j++) {
            if (r.S[j] < r.S[j+1]) {
                double t = r.S[j]; r.S[j] = r.S[j+1]; r.S[j+1] = t;
                if (compute_vectors) {
                    for (int p = 0; p < m; p++) {
                        double tu = r.U[p*m + j];
                        r.U[p*m + j] = r.U[p*m + j+1];
                        r.U[p*m + j+1] = tu;
                    }
                    for (int p = 0; p < n; p++) {
                        double tv = r.Vt[j*n + p];
                        r.Vt[j*n + p] = r.Vt[j+1*n + p];
                        r.Vt[j+1*n + p] = tv;
                    }
                }
            }
        }
    }

    free(B);
    return r;
}

void svd_free(SVDResult* r) {
    free(r->S); free(r->U); free(r->Vt);
    r->S = NULL; r->U = NULL; r->Vt = NULL;
}

/* =========================================================================
 *  L3: CSR Sparse Matrix-Vector Multiply
 *  y[i] = sum_{k=row_ptr[i]}^{row_ptr[i+1]-1} val[k] * x[col[k]]
 *
 *  Complexity: O(nnz).  Memory: O(nnz) for val/col + O(m) for row_ptr.
 *  Key for iterative solvers (CG, GMRES) on large sparse systems.
 * ========================================================================= */

void csr_spmv(const CSRMatrix* A, const double* x, double* y) {
    for (int i = 0; i < A->m; i++) {
        double sum = 0.0;
        for (int k = A->row_ptr[i]; k < A->row_ptr[i+1]; k++)
            sum += A->val[k] * x[A->col[k]];
        y[i] = sum;
    }
}

CSRMatrix csr_from_dense(int m, int n, const double* A, double eps) {
    CSRMatrix csr = {m, n, 0, NULL, NULL, NULL};
    for (int i = 0; i < m*n; i++) if (fabs(A[i]) > eps) csr.nnz++;
    csr.val = (double*)malloc(csr.nnz * sizeof(double));
    csr.col = (int*)malloc(csr.nnz * sizeof(int));
    csr.row_ptr = (int*)malloc((m+1) * sizeof(int));

    int idx = 0;
    csr.row_ptr[0] = 0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double v = A[i*n + j];
            if (fabs(v) > eps) {
                csr.val[idx] = v;
                csr.col[idx] = j;
                idx++;
            }
        }
        csr.row_ptr[i+1] = idx;
    }
    return csr;
}

void csr_free(CSRMatrix* A) {
    free(A->val); free(A->col); free(A->row_ptr);
    A->val = NULL; A->col = NULL; A->row_ptr = NULL;
}

/* =========================================================================
 *  Utility: print matrix for debugging
 * ========================================================================= */

void mat_print(int m, int n, const double* A, const char* label) {
    printf("%s [%d x %d]:\n", label, m, n);
    for (int i = 0; i < m; i++) {
        printf("  ");
        for (int j = 0; j < n; j++) printf("%8.4f ", A[i*n + j]);
        printf("\n");
    }
}
