#include "sparse_matrix.h"
#include "iterative_solvers.h"
#include "blas_ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* ── Callback: y = A_sparse * x ──────────────────────────────── */

typedef struct {
    csr_matrix_t A;
} sparse_ctx_t;

static void sparse_matvec(const double *x, double *y, void *vctx)
{
    sparse_ctx_t *ctx = (sparse_ctx_t*)vctx;
    spmv_csr(1.0, &ctx->A, x, 0.0, y);
}

/* ── Build a 1D Poisson matrix (-1, 2, -1) ──────────────────── */

static void build_poisson_1d(int n, csr_matrix_t *A)
{
    int nnz = 3 * n - 2;
    csr_create(A, n, n, nnz);

    A->row_ptr[0] = 0;
    for (int i = 0; i < n; i++) {
        int row_nz = (i == 0 || i == n - 1) ? 2 : 3;
        A->row_ptr[i+1] = A->row_ptr[i] + row_nz;
    }

    int idx = 0;
    for (int i = 0; i < n; i++) {
        if (i > 0) {
            A->col_idx[idx] = i - 1;
            A->values[idx]  = -1.0;
            idx++;
        }
        A->col_idx[idx] = i;
        A->values[idx]  = 2.0;
        idx++;
        if (i < n - 1) {
            A->col_idx[idx] = i + 1;
            A->values[idx]  = -1.0;
            idx++;
        }
    }
}

int main(void)
{
    int n = 20;

    /* ── Build sparse matrix and RHS ──────────────── */
    csr_matrix_t A;
    build_poisson_1d(n, &A);
    printf("=== Sparse Matrix ===\n");
    csr_print(&A);

    double *b = (double*)calloc(n, sizeof(double));
    double *x = (double*)calloc(n, sizeof(double));
    b[0]       = 1.0;
    b[n/2]     = 2.0;
    b[n-1]     = 1.0;

    /* ── Diagonal preconditioner ──────────────────── */
    double *diag = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) diag[i] = 2.0;
    void *jacobi_ctx = NULL;
    precond_jacobi_setup(diag, n, &jacobi_ctx);

    /* ── Sparse context ───────────────────────────── */
    sparse_ctx_t sctx;
    sctx.A = A;

    /* ── CG solver ────────────────────────────────── */
    printf("\n=== CG Solver ===\n");
    for (int i = 0; i < n; i++) x[i] = 0.0;
    solve_info_t cg_info = solver_cg(sparse_matvec, precond_jacobi_apply,
                                     b, x, n, 100, 1e-10, &sctx);
    printf("CG: iter=%d, residual=%.2e, conv=%d\n",
           cg_info.iter, cg_info.residual, cg_info.converged);
    printf("x[0]=%.6f  x[n/2]=%.6f  x[n-1]=%.6f\n", x[0], x[n/2], x[n-1]);

    /* ── BiCGSTAB solver ──────────────────────────── */
    printf("\n=== BiCGSTAB Solver ===\n");
    for (int i = 0; i < n; i++) x[i] = 0.0;
    solve_info_t bicg_info = solver_bicgstab(sparse_matvec, precond_jacobi_apply,
                                             b, x, n, 100, 1e-10, &sctx);
    printf("BiCGSTAB: iter=%d, residual=%.2e, conv=%d\n",
           bicg_info.iter, bicg_info.residual, bicg_info.converged);
    printf("x[0]=%.6f  x[n/2]=%.6f  x[n-1]=%.6f\n", x[0], x[n/2], x[n-1]);

    /* ── GMRES(10) solver ─────────────────────────── */
    printf("\n=== GMRES(10) Solver ===\n");
    for (int i = 0; i < n; i++) x[i] = 0.0;
    solve_info_t gmres_info = solver_gmres(sparse_matvec, precond_jacobi_apply,
                                           b, x, n, 10, 20, 1e-10, &sctx);
    printf("GMRES(10): iter=%d, residual=%.2e, conv=%d\n",
           gmres_info.iter, gmres_info.residual, gmres_info.converged);
    printf("x[0]=%.6f  x[n/2]=%.6f  x[n-1]=%.6f\n", x[0], x[n/2], x[n-1]);

    /* ── Sparse format conversions ────────────────── */
    printf("\n=== Format Conversions ===\n");
    csr_matrix_t Asparse;
    build_poisson_1d(5, &Asparse);

    coo_matrix_t coo_mat;
    csr_to_coo(&Asparse, &coo_mat);
    printf("COO: %d non-zeros\n", coo_mat.nnz);

    csr_matrix_t csr_back;
    coo_to_csr(&coo_mat, &csr_back);
    printf("CSR (from COO): %d non-zeros\n", csr_back.nnz);

    csc_matrix_t csc_mat;
    csr_to_csc(&Asparse, &csc_mat);
    printf("CSC: %d non-zeros\n", csc_mat.nnz);

    /* ── RCM reordering ───────────────────────────── */
    printf("\n=== RCM Reordering ===\n");
    int *perm  = (int*)malloc(Asparse.nrows * sizeof(int));
    int *iperm = (int*)malloc(Asparse.nrows * sizeof(int));
    rcm_ordering(&Asparse, perm, iperm);
    printf("RCM permutation (first 5):");
    for (int i = 0; i < 5; i++) printf(" %d", perm[i]);
    printf("\n");

    /* ── ELLPACK conversion ───────────────────────── */
    printf("\n=== ELLPACK ===\n");
    ellpack_matrix_t ell;
    csr_to_ellpack(&Asparse, &ell);
    printf("ELLPACK: %d rows, max_nz_per_row=%d\n", ell.nrows, ell.max_nz_per_row);

    /* ── Cleanup ──────────────────────────────────── */
    csr_destroy(&A);
    csr_destroy(&Asparse);
    csr_destroy(&csr_back);
    free(coo_mat.row); free(coo_mat.col); free(coo_mat.val);
    free(csc_mat.col_ptr); free(csc_mat.row_idx); free(csc_mat.values);
    free(perm); free(iperm);
    ellpack_destroy(&ell);
    free(b); free(x); free(diag);
    precond_jacobi_free(jacobi_ctx);

    printf("\nDone.\n");
    return 0;
}
