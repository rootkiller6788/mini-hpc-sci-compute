#include "blas_ops.h"
#include "lapack_decomp.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>

static void print_vec(const char *label, int n, const double *x)
{
    printf("%s:", label);
    for (int i = 0; i < n; i++) printf(" %10.6f", x[i]);
    printf("\n");
}

static void print_mat(const char *label, int m, int n, const double *A, int lda)
{
    printf("%s:\n", label);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++)
            printf(" %10.6f", A[i + j * lda]);
        printf("\n");
    }
}

int main(void)
{
    int n = 4;

    /* ── LU decomposition: solve Ax = b ─────────────── */
    {
        double A[16] = {
            2.0, -1.0,  0.0,  0.0,
           -1.0,  2.0, -1.0,  0.0,
            0.0, -1.0,  2.0, -1.0,
            0.0,  0.0, -1.0,  2.0
        };
        double b[4]  = {1.0, 0.0, 0.0, 1.0};
        double Acopy[16];
        int ipiv[4];
        for (int i = 0; i < 16; i++) Acopy[i] = A[i];

        printf("=== LU Decomposition ===\n");
        print_mat("A", n, n, A, n);
        print_vec("b", n, b);

        lu_getrf(n, n, Acopy, n, ipiv);
        lu_getrs(n, 1, Acopy, n, ipiv, b, n, 0);

        print_vec("x (solution)", n, b);
        printf("\n");
    }

    /* ── QR decomposition ───────────────────────────── */
    {
        double A[15] = {
            12.0, -51.0,   4.0,
             6.0, 167.0, -68.0,
            -4.0,  24.0, -41.0,
            20.0,  30.0,  50.0,
            18.0, -90.0,  12.0
        };
        int m = 5, n_qr = 3;
        double tau[3];

        printf("=== QR Decomposition ===\n");
        double *Q = (double*)malloc(m * m * sizeof(double));

        qr_householder(m, n_qr, A, m, tau);
        qr_form_q(m, m, A, m, tau, Q, m);

        double R[25];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                R[i + j * m] = (i < m && j < m) ? A[i + j * m] : 0.0;

        double QTQ[25] = {0};
        blas_gemm(m, m, m, 1.0, Q, m, Q, m, 0.0, QTQ, m);

        double id_err = 0.0;
        for (int i = 0; i < m; i++)
            QTQ[i + i * m] -= 1.0;
        for (int i = 0; i < 25; i++)
            id_err += fabs(QTQ[i]);

        printf("||QᵀQ - I||_F = %e\n", id_err);
        free(Q);
    }

    /* ── Cholesky ───────────────────────────────────── */
    {
        double A[16] = {
            4.0, 12.0, -16.0,  0.0,
           12.0, 37.0, -43.0,  0.0,
          -16.0,-43.0,  98.0,  0.0,
            0.0,  0.0,   0.0,  1.0
        };
        double b[4] = {1.0, 1.0, 1.0, 1.0};
        double Acopy[16];
        for (int i = 0; i < 16; i++) Acopy[i] = A[i];

        printf("=== Cholesky LLᵀ ===\n");
        int info = cholesky_llt(4, Acopy, 4, 0);
        if (info == 0) {
            cholesky_solve(4, 1, Acopy, 4, b, 4, 0);
            print_vec("x (chol solve)", 4, b);
        } else {
            printf("Cholesky failed at %d\n", info);
        }
    }

    /* ── Symmetric eigenvalue ───────────────────────── */
    {
        double A[9] = {
            4.0, 1.0, 0.0,
            1.0, 3.0, 1.0,
            0.0, 1.0, 2.0
        };
        double W[3];

        printf("\n=== Symmetric Eigenvalue ===\n");
        symm_eigen_qr(3, A, 3, W);
        print_vec("Eigenvalues", 3, W);
    }

    /* ── SVD ────────────────────────────────────────── */
    {
        double A[9] = {
            3.0, 2.0,  2.0,
            2.0, 3.0, -2.0,
            1.0, 1.0,  1.0
        };
        double S[3];
        double U[9], VT[9];

        printf("\n=== SVD (Golub-Reinsch) ===\n");
        svd_golub_reinsch(3, 3, A, 3, S, U, 3, VT, 3);
        print_vec("Singular values", 3, S);
    }

    return 0;
}
