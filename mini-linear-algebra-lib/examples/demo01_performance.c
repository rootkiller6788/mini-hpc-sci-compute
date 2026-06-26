#include "blas_ops.h"
#include "lapack_decomp.h"
#include "sparse_matrix.h"
#include "iterative_solvers.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

static double wall_time(void)
{
    return (double)clock() / CLOCKS_PER_SEC;
}

static void fill_random(int m, int n, double *A, int lda)
{
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++)
            A[i + j * lda] = (double)rand() / RAND_MAX * 2.0 - 1.0;
}

static void fill_random_spd(int n, double *A, int lda)
{
    double *B = (double*)malloc(n * n * sizeof(double));
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++)
            B[i + j * n] = (double)rand() / RAND_MAX * 2.0 - 1.0;
    /* A = B * Bᵀ (guaranteed SPD) */
    blas_gemm(n, n, n, 1.0, B, n, B, n, 0.0, A, lda);
    for (int i = 0; i < n; i++) A[i + i * lda] += n;
    free(B);
}

/* ── Benchmark: GEMM ─────────────────────────────────────────── */

static void bench_gemm(void)
{
    printf("=== GEMM Benchmark ===\n");
    int sizes[] = {64, 128, 256, 512, 1024};
    int n_sizes = 5;

    printf("%8s %12s %12s %12s %12s\n",
           "Size", "Naive(s)", "Tiled(s)", "Speedup", "GFLOPS");

    for (int si = 0; si < n_sizes; si++) {
        int N = sizes[si];
        double *A = (double*)malloc(N * N * sizeof(double));
        double *B = (double*)malloc(N * N * sizeof(double));
        double *C = (double*)calloc(N * N, sizeof(double));
        double *C2 = (double*)calloc(N * N, sizeof(double));

        fill_random(N, N, A, N);
        fill_random(N, N, B, N);

        int repeats = (N <= 256) ? 5 : 2;

        double t0 = wall_time();
        for (int r = 0; r < repeats; r++)
            blas_gemm(N, N, N, 1.0, A, N, B, N, 0.0, C, N);
        double t_naive = (wall_time() - t0) / repeats;

        double t1 = wall_time();
        for (int r = 0; r < repeats; r++)
            blas_gemm_tiled(N, N, N, 1.0, A, N, B, N, 0.0, C2, N,
                            64, 64, 64);
        double t_tiled = (wall_time() - t1) / repeats;

        double flops = 2.0 * N * N * N;
        double gflops_tiled = flops / t_tiled / 1e9;

        printf("%8d %12.6f %12.6f %12.2f %12.2f\n",
               N, t_naive, t_tiled, t_naive / (t_tiled + 1e-14), gflops_tiled);

        free(A); free(B); free(C); free(C2);
    }
}

/* ── Benchmark: LU decomposition ──────────────────────────────── */

static void bench_lu(void)
{
    printf("\n=== LU Decomposition Benchmark ===\n");
    int sizes[] = {64, 128, 256, 512, 1024};
    int n_sizes = 5;

    printf("%8s %12s %12s\n", "Size", "LU Time(s)", "Solve(s)");

    for (int si = 0; si < n_sizes; si++) {
        int N = sizes[si];
        double *A = (double*)malloc(N * N * sizeof(double));
        double *b = (double*)malloc(N * sizeof(double));
        int *ipiv = (int*)malloc(N * sizeof(int));

        fill_random(N, N, A, N);
        for (int i = 0; i < N; i++) b[i] = (double)rand() / RAND_MAX;

        int repeats = (N <= 256) ? 3 : 1;

        double t0 = wall_time();
        for (int r = 0; r < repeats; r++) {
            double *Acopy = (double*)malloc(N * N * sizeof(double));
            for (int i = 0; i < N * N; i++) Acopy[i] = A[i];
            lu_getrf(N, N, Acopy, N, ipiv);
            free(Acopy);
        }
        double t_lu = (wall_time() - t0) / repeats;

        double t1 = wall_time();
        for (int r = 0; r < repeats; r++) {
            double *Acopy = (double*)malloc(N * N * sizeof(double));
            for (int i = 0; i < N * N; i++) Acopy[i] = A[i];
            lu_getrf(N, N, Acopy, N, ipiv);
            lu_getrs(N, 1, Acopy, N, ipiv, b, N, 0);
            free(Acopy);
        }
        double t_solve = (wall_time() - t1) / repeats - t_lu;

        printf("%8d %12.6f %12.6f\n", N, t_lu, t_solve);

        free(A); free(b); free(ipiv);
    }
}

/* ── Benchmark: Conjugate Gradient ────────────────────────────── */

typedef struct {
    int n;
    double *A;
} dense_ctx_t;

static void dense_matvec(const double *x, double *y, void *vctx)
{
    dense_ctx_t *ctx = (dense_ctx_t*)vctx;
    blas_gemv(ctx->n, ctx->n, 1.0, ctx->A, ctx->n, x, 1, 0.0, y, 1);
}

typedef struct {
    int n;
    double *diag;
} diag_ctx_t;

static void diag_precond(const double *r, double *z, void *vctx)
{
    diag_ctx_t *ctx = (diag_ctx_t*)vctx;
    for (int i = 0; i < ctx->n; i++)
        z[i] = r[i] / ctx->diag[i];
}

static void bench_cg(void)
{
    printf("\n=== CG Benchmark ===\n");
    int sizes[] = {64, 128, 256, 512, 1024, 2048};
    int n_sizes = 6;

    printf("%8s %8s %12s\n", "Size", "Iters", "Time(s)");

    for (int si = 0; si < n_sizes; si++) {
        int N = sizes[si];

        dense_ctx_t dctx;
        dctx.n = N;
        dctx.A = (double*)malloc(N * N * sizeof(double));

        diag_ctx_t pctx;
        pctx.n = N;
        pctx.diag = (double*)malloc(N * sizeof(double));

        fill_random_spd(N, dctx.A, N);
        for (int i = 0; i < N; i++) pctx.diag[i] = dctx.A[i + i * N];

        double *b = (double*)malloc(N * sizeof(double));
        double *x = (double*)calloc(N, sizeof(double));
        for (int i = 0; i < N; i++) b[i] = (double)rand() / RAND_MAX;

        double t0 = wall_time();
        solve_info_t info = solver_cg(dense_matvec, diag_precond,
                                      b, x, N, 1000, 1e-8, &dctx);
        double t_cg = wall_time() - t0;

        printf("%8d %8d %12.6f\n", N, info.iter, t_cg);

        free(dctx.A); free(pctx.diag); free(b); free(x);
    }
}

/* ── Benchmark: Cholesky vs CG ────────────────────────────────── */

static void bench_cholesky_cg(void)
{
    printf("\n=== Cholesky vs CG (SPD) ===\n");
    int sizes[] = {32, 64, 128, 256, 512};
    int n_sizes = 5;

    printf("%8s %12s %12s %12s\n",
           "Size", "Chol Time", "CG Time", "CG Iters");

    for (int si = 0; si < n_sizes; si++) {
        int N = sizes[si];

        double *A = (double*)malloc(N * N * sizeof(double));
        fill_random_spd(N, A, N);

        double t0 = wall_time();
        double *Acopy = (double*)malloc(N * N * sizeof(double));
        for (int i = 0; i < N * N; i++) Acopy[i] = A[i];
        cholesky_llt(N, Acopy, N, 0);
        double t_chol = wall_time() - t0;
        free(Acopy);

        dense_ctx_t dctx = {N, A};
        double *b = (double*)malloc(N * sizeof(double));
        double *x = (double*)calloc(N, sizeof(double));
        for (int i = 0; i < N; i++) b[i] = 1.0;

        void *jac_ctx = NULL;
        double *diag = (double*)malloc(N * sizeof(double));
        for (int i = 0; i < N; i++) diag[i] = A[i + i * N];
        precond_jacobi_setup(diag, N, &jac_ctx);

        double t1 = wall_time();
        solve_info_t cg_info = solver_cg(dense_matvec, precond_jacobi_apply,
                                         b, x, N, 1000, 1e-8, &dctx);
        double t_cg = wall_time() - t1;

        printf("%8d %12.6f %12.6f %12d\n",
               N, t_chol, t_cg, cg_info.iter);

        free(A); free(b); free(x); free(diag);
        precond_jacobi_free(jac_ctx);
    }
}

/* ── Main ────────────────────────────────────────────────────── */

int main(void)
{
    srand(42);

    printf("mini-linear-algebra-lib Performance Demo\n");
    printf("========================================\n\n");

    bench_gemm();
    bench_lu();
    bench_cg();
    bench_cholesky_cg();

    printf("\nDone.\n");
    return 0;
}
