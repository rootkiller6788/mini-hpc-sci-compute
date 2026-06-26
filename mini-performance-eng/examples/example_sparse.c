#include "sparse_ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(void)
{
    printf("=== Sparse Matrix Operations ===\n\n");

    /* 1D Laplacian matrix */
    {
        printf("--- 1D Laplacian (n=5) ---\n");
        sparse_csr_t A = sparse_laplacian_1d_csr(5);
        printf("Matrix: %d x %d, nnz=%d\n", A.nrows, A.ncols, A.nnz);

        sparse_stats_t s = sparse_statistics(&A);
        sparse_stats_print(&s);

        /* Print matrix structure */
        printf("\nCSR representation:\n");
        for (int i = 0; i < A.nrows; i++) {
            printf("  row %d: ", i);
            for (int j = A.row_ptr[i]; j < A.row_ptr[i + 1]; j++)
                printf("(%d:%.0f) ", A.cols[j], A.vals[j]);
            printf("\n");
        }
        sparse_csr_free(&A);
    }

    /* SpMV test */
    {
        printf("\n--- SpMV: A * x ---\n");
        sparse_csr_t A = sparse_laplacian_1d_csr(5);
        double x[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
        double y[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

        sparse_spmv_csr(1.0, &A, x, 0.0, y);
        printf("x = [");
        for (int i = 0; i < 5; i++) printf("%.1f ", x[i]);
        printf("]\n");
        printf("Ax = [");
        for (int i = 0; i < 5; i++) printf("%.1f ", y[i]);
        printf("]\n");
        sparse_csr_free(&A);
    }

    /* Conjugate Gradient solver */
    {
        printf("\n--- CG Solver (n=20) ---\n");
        int n = 20;
        sparse_csr_t A = sparse_laplacian_1d_csr(n);

        /* b = A * ones, solution should be ones */
        double *ones = malloc((size_t)n * sizeof(double));
        double *b = malloc((size_t)n * sizeof(double));
        double *x = malloc((size_t)n * sizeof(double));

        for (int i = 0; i < n; i++) ones[i] = 1.0;
        sparse_spmv_csr(1.0, &A, ones, 0.0, b);

        int iters = 0;
        double residual = 0.0;
        sparse_cg_solve(&A, b, x, 50, 1e-10, &iters, &residual);

        printf("Iterations: %d, Residual: %.2e\n", iters, residual);
        printf("Solution check: x[0]=%.6f, x[%d]=%.6f (expect 1.0)\n",
               x[0], n/2, x[n/2]);

        /* Verify Ax = b */
        double *ax = malloc((size_t)n * sizeof(double));
        sparse_spmv_csr(1.0, &A, x, 0.0, ax);
        double max_err = 0.0;
        for (int i = 0; i < n; i++) {
            double err = fabs(ax[i] - b[i]);
            if (err > max_err) max_err = err;
        }
        printf("Max |Ax-b|: %.2e\n", max_err);

        free(ones); free(b); free(x); free(ax);
        sparse_csr_free(&A);
    }

    /* PCG with Jacobi */
    {
        printf("\n--- PCG Jacobi (n=30) ---\n");
        int n = 30;
        sparse_csr_t A = sparse_laplacian_1d_csr(n);

        double *b = malloc((size_t)n * sizeof(double));
        double *x = malloc((size_t)n * sizeof(double));

        for (int i = 0; i < n; i++) b[i] = 1.0;

        int iters = 0;
        double residual = 0.0;
        sparse_pcg_jacobi(&A, b, x, 50, 1e-10, &iters, &residual);

        printf("Iterations: %d, Residual: %.2e\n", iters, residual);

        free(b); free(x);
        sparse_csr_free(&A);
    }

    /* 2D Laplacian */
    {
        printf("\n--- 2D Laplacian (4x4 grid) ---\n");
        sparse_csr_t A = sparse_laplacian_2d_csr(4, 4);
        sparse_stats_t s = sparse_statistics(&A);
        printf("Matrix: %d x %d, nnz=%d\n", A.nrows, A.ncols, A.nnz);
        sparse_stats_print(&s);

        /* CG solve on 2D */
        int n = A.nrows;
        double *b = malloc((size_t)n * sizeof(double));
        double *x = malloc((size_t)n * sizeof(double));
        for (int i = 0; i < n; i++) b[i] = 1.0;

        int iters = 0;
        double res = 0.0;
        sparse_cg_solve(&A, b, x, 100, 1e-8, &iters, &res);
        printf("2D CG: %d iterations, residual=%.2e\n", iters, res);

        free(b); free(x);
        sparse_csr_free(&A);
    }

    /* PageRank */
    {
        printf("\n--- PageRank (small web graph) ---\n");
        /* Simple 5-node graph: 0->1, 0->2, 1->2, 2->0, 2->3, 3->4, 4->3 */
        sparse_csr_t G = sparse_csr_create(5, 5, 10);
        int edges[7][2] = {{0,1},{0,2},{1,2},{2,0},{2,3},{3,4},{4,3}};
        int nnz = 0;
        for (int e = 0; e < 7; e++) {
            int r = edges[e][0];
            G.cols[nnz] = edges[e][1];
            G.vals[nnz] = 1.0;
            nnz++;
            while (e + 1 < 7 && edges[e + 1][0] == r) {
                e++;
                G.cols[nnz] = edges[e][1];
                G.vals[nnz] = 1.0;
                nnz++;
            }
            G.row_ptr[r + 1] = nnz;
        }
        for (int i = 0; i < 5; i++)
            if (i == 0 || G.row_ptr[i + 1] == 0)
                G.row_ptr[i + 1] = G.row_ptr[i];
        G.nnz = nnz;

        double rank[5];
        int iters = 0;
        sparse_pagerank(&G, 0.85, rank, 100, 1e-8, &iters);

        printf("Iterations: %d\n", iters);
        printf("PageRank scores:\n");
        for (int i = 0; i < 5; i++)
            printf("  node %d: %.6f\n", i, rank[i]);

        double sum = 0.0;
        for (int i = 0; i < 5; i++) sum += rank[i];
        printf("Sum: %.6f\n", sum);

        sparse_csr_free(&G);
    }

    /* COO to CSR conversion */
    {
        printf("\n--- COO to CSR Conversion ---\n");
        sparse_coo_t coo = sparse_coo_create(3, 3, 6);
        int rows[] = {0, 0, 1, 1, 2, 2};
        int cols[] = {0, 1, 1, 2, 0, 2};
        double vals[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        for (int i = 0; i < 6; i++) {
            coo.row_idx[i] = rows[i];
            coo.col_idx[i] = cols[i];
            coo.vals[i] = vals[i];
        }
        coo.nnz = 6;

        sparse_csr_t csr = sparse_csr_create(3, 3, 6);
        sparse_coo_to_csr(&csr, &coo);

        printf("Converted CSR:\n");
        for (int i = 0; i < csr.nrows; i++) {
            printf("  row %d (%d-%d): ", i, csr.row_ptr[i], csr.row_ptr[i+1]);
            for (int j = csr.row_ptr[i]; j < csr.row_ptr[i + 1]; j++)
                printf("(%d:%.0f) ", csr.cols[j], csr.vals[j]);
            printf("\n");
        }

        sparse_csr_free(&csr);
        sparse_coo_free(&coo);
    }

    /* ILU(0) factorization */
    {
        printf("\n--- ILU(0) Factorization (n=5) ---\n");
        sparse_csr_t A = sparse_laplacian_1d_csr(5);
        sparse_csr_t L = sparse_csr_create(5, 5, A.nnz);
        sparse_csr_t U = sparse_csr_create(5, 5, A.nnz);

        if (sparse_ilu0(&A, &L, &U) == 0) {
            printf("ILU(0) completed.\n");

            /* Verify: L*U should approximate A for ILU */
            printf("L lower-triangular check (col < row for off-diag):\n");
            for (int i = 0; i < L.nrows; i++)
                for (int j = L.row_ptr[i]; j < L.row_ptr[i + 1]; j++)
                    if (L.cols[j] != i)
                        printf("  L[%d][%d] = %.3f\n", i, L.cols[j], L.vals[j]);
        } else {
            printf("ILU(0) failed.\n");
        }

        sparse_csr_free(&L);
        sparse_csr_free(&U);
        sparse_csr_free(&A);
    }

    /* Condition number estimate */
    {
        printf("\n--- Condition Number Estimate ---\n");
        sparse_csr_t A = sparse_laplacian_1d_csr(10);
        double kappa = sparse_condition_estimate(&A, 10);
        printf("Estimated kappa(A) for 1D Laplacian n=10: %.2f\n", kappa);
        sparse_csr_free(&A);

        sparse_csr_t B = sparse_laplacian_1d_csr(100);
        kappa = sparse_condition_estimate(&B, 100);
        printf("Estimated kappa(A) for 1D Laplacian n=100: %.2f\n", kappa);
        sparse_csr_free(&B);
    }

    printf("\nAll sparse examples completed.\n");
    return 0;
}

