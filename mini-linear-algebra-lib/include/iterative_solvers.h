#ifndef ITERATIVE_SOLVERS_H
#define ITERATIVE_SOLVERS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Callback for matrix-vector product y = A*x ──────────────── */

typedef void (*matvec_fn_t)(const double *x, double *y, void *ctx);

/* ── Callback for preconditioner solve z = M^{-1} r ──────────── */

typedef void (*precond_fn_t)(const double *r, double *z, void *ctx);

/* ── Convergence info ────────────────────────────────────────── */

typedef struct {
    int     iter;
    double  residual;
    int     converged;
} solve_info_t;

/* ── Conjugate Gradient (SPD systems) ────────────────────────── */

solve_info_t solver_cg(matvec_fn_t A, precond_fn_t M,
                       const double *b, double *x,
                       int n, int max_iter, double tol,
                       void *ctx);

/* ── GMRES(m) — restarted every m iterations (general) ───────── */

solve_info_t solver_gmres(matvec_fn_t A, precond_fn_t M,
                          const double *b, double *x,
                          int n, int m, int max_cycles, double tol,
                          void *ctx);

/* ── BiCGSTAB (non-symmetric) ────────────────────────────────── */

solve_info_t solver_bicgstab(matvec_fn_t A, precond_fn_t M,
                             const double *b, double *x,
                             int n, int max_iter, double tol,
                             void *ctx);

/* ── Built-in preconditioners ────────────────────────────────── */

void precond_jacobi_setup(const double *diag, int n, void **ctx_out);
void precond_jacobi_apply(const double *r, double *z, void *ctx);
void precond_jacobi_free(void *ctx);

int  precond_ilu0_setup(const double *A_csr_vals,
                        const int *A_row_ptr,
                        const int *A_col_idx,
                        int n, void **ctx_out);
void precond_ilu0_apply(const double *r, double *z, void *ctx);
void precond_ilu0_free(void *ctx);

/* ── Multigrid V-cycle (2-level) ─────────────────────────────── */

void mg_vcycle_setup(int n_fine, void **ctx_out);
void mg_vcycle_apply(const double *r, double *z, void *ctx);
void mg_vcycle_free(void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* ITERATIVE_SOLVERS_H */
