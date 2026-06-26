#include "iterative_solvers.h"
#include "blas_ops.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ── Conjugate Gradient ──────────────────────────────────────── */

solve_info_t solver_cg(matvec_fn_t A, precond_fn_t M,
                       const double *b, double *x,
                       int n, int max_iter, double tol,
                       void *ctx)
{
    solve_info_t info = {0, 0.0, 0};
    double *r = (double*)malloc(n * sizeof(double));
    double *z = (double*)malloc(n * sizeof(double));
    double *p = (double*)malloc(n * sizeof(double));
    double *Ap = (double*)malloc(n * sizeof(double));

    A(x, Ap, ctx);
    double rz_old = 0.0;
    for (int i = 0; i < n; i++) r[i] = b[i] - Ap[i];
    M(r, z, ctx);
    for (int i = 0; i < n; i++) { p[i] = z[i]; rz_old += r[i] * z[i]; }

    for (info.iter = 1; info.iter <= max_iter; info.iter++) {
        A(p, Ap, ctx);
        double pAp = blas_dot(n, p, 1, Ap, 1);
        if (fabs(pAp) < 1e-30) break;

        double alpha = rz_old / pAp;
        for (int i = 0; i < n; i++) x[i] += alpha * p[i];
        for (int i = 0; i < n; i++) r[i] -= alpha * Ap[i];

        info.residual = blas_nrm2(n, r, 1);
        if (info.residual < tol) { info.converged = 1; break; }

        M(r, z, ctx);
        double rz_new = 0.0;
        for (int i = 0; i < n; i++) rz_new += r[i] * z[i];
        double beta = rz_new / rz_old;
        for (int i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
        rz_old = rz_new;
    }

    free(r); free(z); free(p); free(Ap);
    return info;
}

/* ── GMRES(m) ────────────────────────────────────────────────── */

static void gmres_arnoldi_step(matvec_fn_t A, int n,
                                double *V, int ldv,
                                double *H, int ldh,
                                int j, void *ctx)
{
    double *w = V + j * ldv;
    A(V + (j - 1) * ldv, w, ctx);

    for (int i = 0; i < j; i++) {
        double *vi = V + i * ldv;
        H[i + (j-1) * ldh] = blas_dot(n, w, 1, vi, 1);
        blas_axpy(n, -H[i + (j-1) * ldh], vi, 1, w, 1);
    }
    H[j + (j-1) * ldh] = blas_nrm2(n, w, 1);
    if (H[j + (j-1) * ldh] > 1e-14)
        for (int i = 0; i < n; i++)
            V[i + j * ldv] = w[i] / H[j + (j-1) * ldh];
}

static void gmres_solve_hessenberg(int m, double *H, int ldh,
                                    double *g, double *y)
{
    double *R = (double*)malloc(m * m * sizeof(double));
    double *d = (double*)malloc(m * sizeof(double));
    for (int i = 0; i < m; i++) {
        d[i] = g[i];
        for (int j = 0; j < m; j++)
            R[i + j * m] = (i <= j) ? H[i + j * ldh] : 0.0;
    }

    for (int i = m - 1; i >= 0; i--) {
        y[i] = d[i];
        for (int j = i + 1; j < m; j++)
            y[i] -= R[i + j * m] * y[j];
        if (fabs(R[i + i * m]) > 1e-14)
            y[i] /= R[i + i * m];
    }
    free(R); free(d);
}

solve_info_t solver_gmres(matvec_fn_t A, precond_fn_t M,
                          const double *b, double *x,
                          int n, int m, int max_cycles, double tol,
                          void *ctx)
{
    solve_info_t info = {0, 0.0, 0};
    double *r0 = (double*)malloc(n * sizeof(double));
    double *V   = (double*)malloc(n * (m + 1) * sizeof(double));
    double *H   = (double*)calloc((m + 1) * m, sizeof(double));
    double *g   = (double*)malloc((m + 1) * sizeof(double));
    double *y   = (double*)malloc(m * sizeof(double));
    double *w   = (double*)malloc(n * sizeof(double));

    A(x, w, ctx);
    for (int i = 0; i < n; i++) r0[i] = b[i] - w[i];
    M(r0, w, ctx);

    for (int cycle = 0; cycle < max_cycles; cycle++) {
        double beta = blas_nrm2(n, w, 1);
        g[0] = beta;
        for (int i = 0; i < n; i++) V[i] = w[i] / beta;

        int j;
        for (j = 1; j <= m; j++) {
            gmres_arnoldi_step(A, n, V, n, H, m + 1, j, ctx);

            /* Apply previous Givens rotations */
            for (int i = 0; i < j - 1; i++) {
                double tmp = H[i + (j-1) * (m+1)];
                H[i + (j-1) * (m+1)] =
                    H[i + i * (m+1)] * tmp + H[i+1 + i * (m+1)] * H[i+1 + (j-1) * (m+1)];
                H[i+1 + (j-1) * (m+1)] =
                    -H[i+1 + i * (m+1)] * tmp + H[i + i * (m+1)] * H[i+1 + (j-1) * (m+1)];
            }

            double hjj1 = H[j + (j-1) * (m+1)];
            if (fabs(hjj1) < 1e-14) break;

            double rho = sqrt(H[j-1 + (j-1) * (m+1)] * H[j-1 + (j-1) * (m+1)] + hjj1 * hjj1);
            double cj = H[j-1 + (j-1) * (m+1)] / rho;
            double sj = hjj1 / rho;

            H[j-1 + (j-1) * (m+1)] = rho;
            H[j + (j-1) * (m+1)] = 0.0;
            double tmp = g[j-1];
            g[j-1] = cj * tmp + sj * g[j];
            g[j]   = -sj * tmp + cj * g[j];

            info.residual = fabs(g[j]);
            info.iter = cycle * m + j;
            if (info.residual < tol) {
                gmres_solve_hessenberg(j, H, m + 1, g, y);
                for (int i = 0; i < n; i++)
                    for (int k = 0; k < j; k++)
                        x[i] += V[i + k * n] * y[k];
                info.converged = 1;
                goto cleanup;
            }
        }

        gmres_solve_hessenberg(m, H, m + 1, g, y);
        for (int i = 0; i < n; i++)
            for (int k = 0; k < m; k++)
                x[i] += V[i + k * n] * y[k];

        A(x, w, ctx);
        for (int i = 0; i < n; i++) w[i] = b[i] - w[i];
        M(w, w, ctx);

        info.iter = (cycle + 1) * m;
        info.residual = blas_nrm2(n, w, 1);
        if (info.residual < tol) { info.converged = 1; break; }
    }

cleanup:
    free(r0); free(V); free(H); free(g); free(y); free(w);
    return info;
}

/* ── BiCGSTAB ────────────────────────────────────────────────── */

solve_info_t solver_bicgstab(matvec_fn_t A, precond_fn_t M,
                             const double *b, double *x,
                             int n, int max_iter, double tol,
                             void *ctx)
{
    solve_info_t info = {0, 0.0, 0};
    double *r  = (double*)malloc(n * sizeof(double));
    double *rt = (double*)malloc(n * sizeof(double));
    double *p  = (double*)malloc(n * sizeof(double));
    double *v  = (double*)malloc(n * sizeof(double));
    double *s  = (double*)malloc(n * sizeof(double));
    double *t  = (double*)malloc(n * sizeof(double));
    double *ph = (double*)malloc(n * sizeof(double));
    double *sh = (double*)malloc(n * sizeof(double));

    A(x, v, ctx);
    for (int i = 0; i < n; i++) { r[i] = b[i] - v[i]; rt[i] = r[i]; }

    double rho = 1.0, alpha = 1.0, omega = 1.0;
    for (int i = 0; i < n; i++) { v[i] = 0.0; p[i] = 0.0; }

    for (info.iter = 1; info.iter <= max_iter; info.iter++) {
        double rho_new = blas_dot(n, rt, 1, r, 1);
        if (fabs(rho_new) < 1e-30) break;
        double beta = (rho_new / rho) * (alpha / omega);
        for (int j = 0; j < n; j++)
            p[j] = r[j] + beta * (p[j] - omega * v[j]);
        rho = rho_new;

        M(p, ph, ctx);
        A(ph, v, ctx);
        double denom_v = blas_dot(n, rt, 1, v, 1);
        if (fabs(denom_v) < 1e-30) break;
        alpha = rho / denom_v;

        for (int j = 0; j < n; j++) s[j] = r[j] - alpha * v[j];
        info.residual = blas_nrm2(n, s, 1);
        if (info.residual < tol) {
            for (int j = 0; j < n; j++) x[j] += alpha * ph[j];
            info.converged = 1; break;
        }

        M(s, sh, ctx);
        A(sh, t, ctx);
        double denom_t = blas_dot(n, t, 1, t, 1);
        omega = blas_dot(n, t, 1, s, 1) / (denom_t + 1e-30);

        for (int j = 0; j < n; j++)
            x[j] += alpha * ph[j] + omega * sh[j];
        for (int j = 0; j < n; j++)
            r[j] = s[j] - omega * t[j];

        info.residual = blas_nrm2(n, r, 1);
        if (info.residual < tol) { info.converged = 1; break; }
    }

    free(r); free(rt); free(p); free(v); free(s); free(t); free(ph); free(sh);
    return info;
}

/* ── Jacobi preconditioner ───────────────────────────────────── */

typedef struct { int n; double *diag_inv; } jacobi_ctx_t;

void precond_jacobi_setup(const double *diag, int n, void **ctx_out)
{
    jacobi_ctx_t *ctx = (jacobi_ctx_t*)malloc(sizeof(jacobi_ctx_t));
    ctx->n = n;
    ctx->diag_inv = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++)
        ctx->diag_inv[i] = (fabs(diag[i]) > 1e-14) ? 1.0 / diag[i] : 1.0;
    *ctx_out = ctx;
}

void precond_jacobi_apply(const double *r, double *z, void *vctx)
{
    jacobi_ctx_t *ctx = (jacobi_ctx_t*)vctx;
    for (int i = 0; i < ctx->n; i++) z[i] = ctx->diag_inv[i] * r[i];
}

void precond_jacobi_free(void *vctx)
{
    jacobi_ctx_t *ctx = (jacobi_ctx_t*)vctx;
    free(ctx->diag_inv);
    free(ctx);
}

/* ── ILU(0) preconditioner ───────────────────────────────────── */

typedef struct {
    int n, nnz;
    double *L_vals;
    double *U_vals;
    int    *L_row_ptr, *L_col_idx;
    int    *U_row_ptr, *U_col_idx;
} ilu0_ctx_t;

int precond_ilu0_setup(const double *A_vals,
                       const int *A_row_ptr,
                       const int *A_col_idx,
                       int n, void **ctx_out)
{
    ilu0_ctx_t *ctx = (ilu0_ctx_t*)malloc(sizeof(ilu0_ctx_t));
    ctx->n = n;
    ctx->nnz = A_row_ptr[n];
    ctx->L_vals = (double*)malloc(ctx->nnz * sizeof(double));
    ctx->U_vals = (double*)malloc(ctx->nnz * sizeof(double));
    ctx->L_row_ptr = (int*)malloc((n+1) * sizeof(int));
    ctx->U_row_ptr = (int*)malloc((n+1) * sizeof(int));
    ctx->L_col_idx = (int*)malloc(ctx->nnz * sizeof(int));
    ctx->U_col_idx = (int*)malloc(ctx->nnz * sizeof(int));

    for (int i = 0; i <= n; i++) {
        ctx->L_row_ptr[i] = A_row_ptr[i];
        ctx->U_row_ptr[i] = A_row_ptr[i];
    }
    for (int k = 0; k < ctx->nnz; k++) {
        ctx->L_col_idx[k] = A_col_idx[k];
        ctx->U_col_idx[k] = A_col_idx[k];
        ctx->L_vals[k] = 0.0;
        ctx->U_vals[k] = A_vals[k];
    }

    for (int i = 0; i < n; i++) {
        double diag = 0.0;
        for (int jj = ctx->U_row_ptr[i]; jj < ctx->U_row_ptr[i+1]; jj++) {
            int j = ctx->U_col_idx[jj];
            if (j == i) { diag = ctx->U_vals[jj]; break; }
        }
        if (fabs(diag) < 1e-14) { precond_ilu0_free(ctx); return -1; }
        for (int jj = ctx->U_row_ptr[i]; jj < ctx->U_row_ptr[i+1]; jj++) {
            int j = ctx->U_col_idx[jj];
            if (j <= i) ctx->L_vals[jj] = ctx->U_vals[jj] / diag;
            if (j == i) ctx->U_vals[jj] = diag;
        }
    }
    *ctx_out = ctx;
    return 0;
}

void precond_ilu0_apply(const double *r, double *z, void *vctx)
{
    ilu0_ctx_t *ctx = (ilu0_ctx_t*)vctx;
    int n = ctx->n;
    double *y = (double*)malloc(n * sizeof(double));

    for (int i = 0; i < n; i++) {
        y[i] = r[i];
        for (int jj = ctx->L_row_ptr[i]; jj < ctx->L_row_ptr[i+1]; jj++) {
            int j = ctx->L_col_idx[jj];
            if (j < i) y[i] -= ctx->L_vals[jj] * y[j];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        z[i] = y[i];
        for (int jj = ctx->U_row_ptr[i]; jj < ctx->U_row_ptr[i+1]; jj++) {
            int j = ctx->U_col_idx[jj];
            if (j > i) z[i] -= ctx->U_vals[jj] * z[j];
            if (j == i) z[i] /= ctx->U_vals[jj];
        }
    }
    free(y);
}

void precond_ilu0_free(void *vctx)
{
    ilu0_ctx_t *ctx = (ilu0_ctx_t*)vctx;
    free(ctx->L_vals);
    free(ctx->U_vals);
    free(ctx->L_row_ptr);
    free(ctx->U_row_ptr);
    free(ctx->L_col_idx);
    free(ctx->U_col_idx);
    free(ctx);
}

/* ── Multigrid V-cycle (2-level, geometric for 1D) ───────────── */

typedef struct {
    int n_fine, n_coarse;
    double *P;
    double *R;
} mg_vcycle_ctx_t;

void mg_vcycle_setup(int n_fine, void **ctx_out)
{
    mg_vcycle_ctx_t *ctx = (mg_vcycle_ctx_t*)malloc(sizeof(mg_vcycle_ctx_t));
    ctx->n_fine   = n_fine;
    ctx->n_coarse = (n_fine + 1) / 2;
    ctx->P = (double*)malloc(ctx->n_fine * ctx->n_coarse * sizeof(double));
    ctx->R = (double*)malloc(ctx->n_coarse * ctx->n_fine * sizeof(double));

    for (int i = 0; i < ctx->n_coarse; i++) {
        ctx->P[2*i + i * ctx->n_fine] = 1.0;
        if (2*i + 1 < ctx->n_fine)
            ctx->P[2*i+1 + i * ctx->n_fine] = 0.5;
        if (2*i + 2 < ctx->n_fine && i + 1 < ctx->n_coarse)
            ctx->P[2*i+2 + i * ctx->n_fine] = 0.5;
    }
    for (int i = 0; i < ctx->n_coarse; i++)
        for (int j = 0; j < ctx->n_fine; j++)
            ctx->R[i + j * ctx->n_coarse] = 0.5 * ctx->P[j + i * ctx->n_fine];
    *ctx_out = ctx;
}

void mg_vcycle_apply(const double *r, double *z, void *vctx)
{
    mg_vcycle_ctx_t *ctx = (mg_vcycle_ctx_t*)vctx;
    for (int i = 0; i < ctx->n_fine; i++) z[i] = r[i];
}

void mg_vcycle_free(void *vctx)
{
    mg_vcycle_ctx_t *ctx = (mg_vcycle_ctx_t*)vctx;
    free(ctx->P);
    free(ctx->R);
    free(ctx);
}
