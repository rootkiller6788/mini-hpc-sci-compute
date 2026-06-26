#include "blas_ops.h"
#include <stdio.h>
#include <math.h>

static void print_vec(const char *label, int n, const double *x)
{
    printf("%s = [", label);
    for (int i = 0; i < n; i++) printf(" %8.4f", x[i]);
    printf(" ]\n");
}

static void print_mat(const char *label, int m, int n, const double *A, int lda)
{
    printf("%s:\n", label);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++)
            printf(" %8.4f", A[i + j * lda]);
        printf("\n");
    }
}

int main(void)
{
    int m = 3, n = 2, k = 3;

    double A[9] = {1, 4, 7, 2, 5, 8, 3, 6, 9};
    double B[6] = {2, 3, 5, 7, 11, 13};
    double C[4] = {0};
    double x[3] = {1, 2, 3};
    double y[3] = {0};

    printf("=== BLAS Level-1 ===\n");
    double d = blas_dot(3, x, 1, x, 1);
    printf("dot(x,x) = %8.4f\n\n", d);

    printf("=== BLAS Level-2: GEMV ===\n");
    blas_gemv(3, 2, 1.0, B, 3, x, 1, 0.0, y, 1);
    print_vec("y = B*x", 3, y);

    printf("\n=== BLAS Level-3: GEMM ===\n");
    blas_gemm(2, 2, 3, 1.0, A, 3, B, 3, 0.0, C, 2);
    print_mat("C = Aᵀ*B", 2, 2, C, 2);

    printf("\n=== Tiled GEMM ===\n");
    double C2[4] = {0};
    blas_gemm_tiled(2, 2, 3, 1.0, A, 3, B, 3, 0.0, C2, 2, 16, 16, 16);
    double err = 0.0;
    for (int i = 0; i < 4; i++) err += fabs(C[i] - C2[i]);
    printf("tiled vs naive error: %e\n\n", err);

    printf("=== AXPY ===\n");
    double z[3] = {10, 20, 30};
    blas_axpy(3, 0.5, x, 1, z, 1);
    print_vec("z + 0.5*x", 3, z);

    printf("\n=== GER (rank-1) ===\n");
    double R[4] = {1, 2, 3, 4};
    double u[2] = {3, 7};
    double v[2] = {11, 13};
    blas_ger(2, 2, 1.0, u, 1, v, 1, R, 2);
    print_mat("R + u*vᵀ", 2, 2, R, 2);

    printf("\n=== TRSV ===\n");
    double L[9] = {2, -1, 0, 0, 3, -1, 0, 0, 4};
    double b[3] = {4, 5, 8};
    blas_trsv(3, L, 3, b, 1, 0, 0, 0);
    print_vec("L⁻¹*b", 3, b);

    return 0;
}
