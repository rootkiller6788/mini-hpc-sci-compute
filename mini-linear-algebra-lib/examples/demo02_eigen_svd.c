#include "eigen_solver.h"
#include "lapack_decomp.h"
#include "blas_ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static void print_vec(const char *label, int n, const double *x)
{
    printf("%s:", label);
    for (int i = 0; i < n; i++) printf(" %10.6f", x[i]);
    printf("\n");
}

static void print_mat(const char *label, int m, int n,
                      const double *A, int lda)
{
    printf("%s:\n", label);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++)
            printf(" %10.6f", A[i + j * lda]);
        printf("\n");
    }
}

/* ── Matvec callback for dense symmetric A ───────────────────── */

typedef struct {
    int n;
    const double *A;
    int lda;
} matvec_ctx_t;

static void matvec_dense(const double *x, double *y, void *vctx)
{
    matvec_ctx_t *ctx = (matvec_ctx_t*)vctx;
    blas_gemv(ctx->n, ctx->n, 1.0, ctx->A, ctx->lda, x, 1, 0.0, y, 1);
}

static void matvec_dense_t(const double *x, double *y, void *vctx)
{
    matvec_ctx_t *ctx = (matvec_ctx_t*)vctx;
    for (int i = 0; i < ctx->n; i++) {
        y[i] = 0.0;
        for (int j = 0; j < ctx->n; j++)
            y[i] += ctx->A[j + i * ctx->lda] * x[j];
    }
}

/* ── Build symmetric test matrix ─────────────────────────────── */

static void build_spd_matrix(int n, double *A, int lda)
{
    double *B = (double*)malloc(n * n * sizeof(double));
    srand(123);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++)
            B[i + j * n] = (double)rand() / RAND_MAX * 2.0 - 1.0;
    blas_gemm(n, n, n, 1.0, B, n, B, n, 0.0, A, lda);
    for (int i = 0; i < n; i++) A[i + i * lda] += 2.0 * n;
    free(B);
}

/* ── Compute Rayleigh quotient ───────────────────────────────── */

static double rayleigh_quotient(const double *A, int lda,
                                const double *v, int n)
{
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) {
        double Av = 0.0;
        for (int j = 0; j < n; j++)
            Av += A[i + j * lda] * v[j];
        num += v[i] * Av;
        den += v[i] * v[i];
    }
    return num / den;
}

/* ── Demo: Power iteration ──────────────────────────────────── */

static void demo_power(void)
{
    printf("=== Power Iteration ===\n");

    int n = 6;
    double A[36] = {
        4.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        1.0, 3.0, 1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 5.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 4.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0, 3.0, 1.0,
        1.0, 0.0, 0.0, 0.0, 1.0, 4.0
    };

    double eigval, eigvec[6];
    int iters = power_iteration(n, A, n, &eigval, eigvec, 200, 1e-12);

    printf("Dominant eigenvalue: %.8f  (iter=%d)\n", eigval, iters);
    printf("Rayleigh quotient:   %.8f\n",
           rayleigh_quotient(A, n, eigvec, n));
    print_vec("Eigenvector", n, eigvec);

    double *Av = (double*)malloc(n * sizeof(double));
    matvec_ctx_t ctx = {n, A, n};
    matvec_dense(eigvec, Av, &ctx);
    double err = 0.0;
    for (int i = 0; i < n; i++)
        err += fabs(Av[i] - eigval * eigvec[i]);
    printf("||Av - λv||_1 = %.2e\n\n", err);
    free(Av);
}

/* ── Demo: Inverse iteration ────────────────────────────────── */

static void demo_inverse(void)
{
    printf("=== Inverse Iteration (shifted) ===\n");

    int n = 4;
    double A[16] = {
        5.0, 1.0, 0.0, 0.0,
        1.0, 4.0, 1.0, 0.0,
        0.0, 1.0, 3.0, 1.0,
        0.0, 0.0, 1.0, 2.0
    };
    double sigma = 2.5;
    double eigval, eigvec[4];

    int iters = inverse_iteration(n, A, n, sigma, &eigval, eigvec, 100, 1e-12);

    printf("Shift: %.4f,  Found eigenvalue: %.8f  (iter=%d)\n",
           sigma, eigval, iters);
    printf("Rayleigh quotient: %.8f\n",
           rayleigh_quotient(A, n, eigvec, n));
    print_vec("Eigenvector", n, eigvec);
    printf("\n");
}

/* ── Demo: QR algorithm (Francis double-shift) ──────────────── */

static void demo_qr_algorithm(void)
{
    printf("=== QR Algorithm (Francis implicit double-shift) ===\n");

    int n = 5;
    double A[25] = {
        5.0, 1.0, 0.0, 0.0, 0.0,
        1.0, 4.0, 1.0, 0.0, 0.0,
        0.0, 1.0, 3.0, 1.0, 0.0,
        0.0, 0.0, 1.0, 2.0, 1.0,
        0.0, 0.0, 0.0, 1.0, 1.0
    };

    double eig_real[5], eig_imag[5];

    qr_algorithm_francis(n, A, n, eig_real, eig_imag);
    print_vec("Real eigenvalues", n, eig_real);
    print_vec("Imag eigenvalues", n, eig_imag);

    printf("\nReference (Jacobi): ");
    double A2[25];
    for (int i = 0; i < 25; i++) A2[i] = A[i];
    double W[5];
    symm_eigen_qr(5, A2, 5, W);
    print_vec("", 5, W);
    printf("\n");
}

/* ── Demo: Arnoldi iteration ─────────────────────────────────── */

static void demo_arnoldi(void)
{
    printf("=== Arnoldi Iteration ===\n");

    int n = 6;
    double A_mat[36] = {
        10.0, 1.0, 0.0, 0.0, 0.0, 1.0,
         1.0, 9.0, 1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 8.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 7.0, 1.0, 0.0,
         0.0, 0.0, 0.0, 1.0, 6.0, 1.0,
         1.0, 0.0, 0.0, 0.0, 1.0, 5.0
    };

    matvec_ctx_t a_ctx = {n, A_mat, n};
    int max_k = n;
    double *H = (double*)calloc(max_k * max_k, sizeof(double));
    double *V = (double*)calloc(n * max_k, sizeof(double));
    double beta;

    int k = arnoldi_iteration(matvec_dense, n, max_k, H, max_k,
                               V, n, &beta, &a_ctx);

    printf("Arnoldi produced k=%d (beta=%.6f)\n", k, beta);
    printf("Hessenberg H (%dx%d):\n", k, k);
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++)
            printf(" %9.4f", (j >= i-1) ? H[i + j * max_k] : 0.0);
        printf("\n");
    }

    /* Check V is orthonormal */
    double v_err = 0.0;
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++) {
            double d = blas_dot(n, V + i * n, 1, V + j * n, 1);
            if (i == j) d -= 1.0;
            v_err += fabs(d);
        }
    printf("||VᵀV - I||_1 = %.2e\n\n", v_err);

    free(H); free(V);
}

/* ── Demo: Lanczos (symmetric) ───────────────────────────────── */

static void demo_lanczos(void)
{
    printf("=== Lanczos Tridiagonalization ===\n");

    int n = 8;
    double A_mat[64];
    build_spd_matrix(n, A_mat, n);

    matvec_ctx_t a_ctx = {n, A_mat, n};
    int max_k = n;
    double *alpha = (double*)malloc(n * sizeof(double));
    double *beta  = (double*)malloc(n * sizeof(double));
    double *V_lanc = (double*)malloc(n * n * sizeof(double));

    int k = lanczos_tridiag(matvec_dense, n, max_k,
                             alpha, beta, V_lanc, n, &a_ctx);

    printf("Lanczos produced k=%d\n", k);
    printf("Diagonal (alpha):");
    for (int i = 0; i < k; i++) printf(" %10.6f", alpha[i]);
    printf("\nSubdiag  (beta):");
    for (int i = 1; i < k; i++) printf(" %10.6f", beta[i]);
    printf("\n");

    /* Use symm_eigen_qr on the tridiagonal to get Ritz values */
    double *T = (double*)calloc(k * k, sizeof(double));
    for (int i = 0; i < k; i++) {
        T[i + i * k] = alpha[i];
        if (i > 0) {
            T[i-1 + i * k] = beta[i];
            T[i + (i-1) * k] = beta[i];
        }
    }
    double *ritz = (double*)malloc(k * sizeof(double));
    symm_eigen_qr(k, T, k, ritz);

    double *true_eig = (double*)malloc(n * sizeof(double));
    double *Acopy = (double*)malloc(n * n * sizeof(double));
    for (int i = 0; i < n * n; i++) Acopy[i] = A_mat[i];
    symm_eigen_qr(n, Acopy, n, true_eig);

    printf("Ritz values (largest 3):");
    for (int i = 0; i < 3; i++) printf(" %10.6f", ritz[k-1-i]);
    printf("\nTrue eigv  (largest 3):");
    for (int i = 0; i < 3; i++) printf(" %10.6f", true_eig[n-1-i]);
    printf("\n\n");

    free(alpha); free(beta); free(V_lanc); free(T); free(ritz);
    free(true_eig); free(Acopy);
}

/* ── Demo: Golub-Kahan bidiagonalization ─────────────────────── */

static void demo_golub_kahan(void)
{
    printf("=== Golub-Kahan Bidiagonalization ===\n");

    int m = 6, n = 4;
    double *A_mat = (double*)malloc(m * n * sizeof(double));
    srand(42);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++)
            A_mat[i + j * m] = (double)rand() / RAND_MAX * 5.0;

    matvec_ctx_t a_ctx  = {n, A_mat, m};
    matvec_ctx_t at_ctx = {m, A_mat, m};

    double *alpha = (double*)calloc(n, sizeof(double));
    double *beta  = (double*)calloc(n, sizeof(double));
    double *U_gk  = (double*)calloc(m * n, sizeof(double));
    double *V_gk  = (double*)calloc(n * n, sizeof(double));

    /* For matvec_dense_t we need to manually handle shapes */
    int k = golub_kahan_bidiag(matvec_dense, matvec_dense_t,
                                m, n, alpha, beta,
                                U_gk, m, V_gk, n, &a_ctx);

    printf("Bidiagonalization produced k=%d\n", k);
    printf("Alpha (diagonal):");
    for (int i = 0; i < k; i++) printf(" %10.6f", alpha[i]);
    printf("\nBeta  (superdiag):");
    for (int i = 0; i < k; i++) printf(" %10.6f", beta[i]);

    /* Check U orthonormality */
    double u_err = 0.0;
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++) {
            double d = blas_dot(m, U_gk + i * m, 1, U_gk + j * m, 1);
            if (i == j) d -= 1.0;
            u_err += fabs(d);
        }
    printf("\n||UᵀU - I||_1 = %.2e\n", u_err);

    /* Check V orthonormality */
    double v_err = 0.0;
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++) {
            double d = blas_dot(n, V_gk + i * n, 1, V_gk + j * n, 1);
            if (i == j) d -= 1.0;
            v_err += fabs(d);
        }
    printf("||VᵀV - I||_1 = %.2e\n\n", v_err);

    free(A_mat); free(alpha); free(beta); free(U_gk); free(V_gk);
}

/* ── Demo: Spectrum slicing ──────────────────────────────────── */

static void demo_spectrum_slicing(void)
{
    printf("=== Spectrum Slicing ===\n");

    int n = 10;
    double A_spec[100];
    build_spd_matrix(n, A_spec, n);

    matvec_ctx_t a_ctx = {n, A_spec, n};

    double a = 0.0, b = 10.0;
    int k_out;
    double eigvals[10];

    spectrum_slicing(matvec_dense, n, a, b, &k_out, eigvals, &a_ctx);

    printf("Eigenvalues in [%.2f, %.2f]: %d found\n", a, b, k_out);
    print_vec("Eigenvalues", k_out, eigvals);

    double *true_eig = (double*)malloc(n * sizeof(double));
    double *Acopy = (double*)malloc(n * n * sizeof(double));
    for (int i = 0; i < n * n; i++) Acopy[i] = A_spec[i];
    symm_eigen_qr(n, Acopy, n, true_eig);

    printf("True eigenvalues (all):");
    for (int i = 0; i < n; i++) printf(" %10.6f", true_eig[i]);
    printf("\n\n");

    free(true_eig); free(Acopy);
}

/* ── Main ────────────────────────────────────────────────────── */

int main(void)
{
    printf("mini-linear-algebra-lib Eigen / SVD Demo\n");
    printf("========================================\n\n");

    demo_power();
    demo_inverse();
    demo_qr_algorithm();
    demo_arnoldi();
    demo_lanczos();
    demo_golub_kahan();
    demo_spectrum_slicing();

    printf("Done.\n");
    return 0;
}
