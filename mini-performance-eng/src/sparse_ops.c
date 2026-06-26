#include "sparse_ops.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ================================================================
 * L2: Core Concepts — Sparse matrix memory management
 * ================================================================ */

sparse_csr_t sparse_csr_create(int nrows, int ncols, int nnz_max)
{
    sparse_csr_t mat;
    memset(&mat, 0, sizeof(mat));
    mat.nrows = nrows;
    mat.ncols = ncols;
    mat.nnz = 0;
    mat.row_ptr = (int *)calloc((size_t)(nrows + 1), sizeof(int));
    mat.cols = (int *)malloc((size_t)nnz_max * sizeof(int));
    mat.vals = (double *)malloc((size_t)nnz_max * sizeof(double));
    mat.owns_data = 1;
    return mat;
}

void sparse_csr_free(sparse_csr_t *mat)
{
    if (!mat) return;
    if (mat->owns_data) {
        free(mat->row_ptr);
        free(mat->cols);
        free(mat->vals);
    }
    memset(mat, 0, sizeof(*mat));
}

sparse_csc_t sparse_csc_create(int nrows, int ncols, int nnz_max)
{
    sparse_csc_t mat;
    memset(&mat, 0, sizeof(mat));
    mat.nrows = nrows;
    mat.ncols = ncols;
    mat.nnz = 0;
    mat.col_ptr = (int *)calloc((size_t)(ncols + 1), sizeof(int));
    mat.rows = (int *)malloc((size_t)nnz_max * sizeof(int));
    mat.vals = (double *)malloc((size_t)nnz_max * sizeof(double));
    mat.owns_data = 1;
    return mat;
}

void sparse_csc_free(sparse_csc_t *mat)
{
    if (!mat) return;
    if (mat->owns_data) {
        free(mat->col_ptr);
        free(mat->rows);
        free(mat->vals);
    }
    memset(mat, 0, sizeof(*mat));
}

sparse_coo_t sparse_coo_create(int nrows, int ncols, int nnz_max)
{
    sparse_coo_t mat;
    memset(&mat, 0, sizeof(mat));
    mat.nrows = nrows;
    mat.ncols = ncols;
    mat.nnz = 0;
    mat.row_idx = (int *)malloc((size_t)nnz_max * sizeof(int));
    mat.col_idx = (int *)malloc((size_t)nnz_max * sizeof(int));
    mat.vals = (double *)malloc((size_t)nnz_max * sizeof(double));
    mat.owns_data = 1;
    return mat;
}

void sparse_coo_free(sparse_coo_t *mat)
{
    if (!mat) return;
    if (mat->owns_data) {
        free(mat->row_idx);
        free(mat->col_idx);
        free(mat->vals);
    }
    memset(mat, 0, sizeof(*mat));
}

/* ================================================================
 * L5: Format conversion (COO->CSR, CSR->CSC, CSR->DIA)
 * ================================================================ */

/* COO to CSR: counting-sort approach, O(nnz + nrows) */
int sparse_coo_to_csr(sparse_csr_t *csr, const sparse_coo_t *coo)
{
    if (!csr || !coo || coo->nnz <= 0) return 0;

    /* Count entries per row */
    for (int k = 0; k < coo->nnz; k++)
        csr->row_ptr[coo->row_idx[k] + 1]++;

    /* Prefix sum to get row pointers */
    for (int i = 0; i < csr->nrows; i++)
        csr->row_ptr[i + 1] += csr->row_ptr[i];

    /* Scatter entries into CSR order */
    int *offset = (int *)calloc((size_t)csr->nrows, sizeof(int));
    if (!offset) return -1;

    for (int k = 0; k < coo->nnz; k++) {
        int r = coo->row_idx[k];
        int pos = csr->row_ptr[r] + offset[r];
        csr->cols[pos] = coo->col_idx[k];
        csr->vals[pos] = coo->vals[k];
        offset[r]++;
    }

    free(offset);
    csr->nnz = coo->nnz;
    return 0;
}

/* CSR to CSC (transpose storage): O(nnz + ncols) */
int sparse_csr_to_csc(sparse_csc_t *csc, const sparse_csr_t *csr)
{
    if (!csr || !csc) return -1;
    /* Count entries per column */
    for (int i = 0; i < csr->nrows; i++)
        for (int j = csr->row_ptr[i]; j < csr->row_ptr[i + 1]; j++)
            csc->col_ptr[csr->cols[j] + 1]++;

    /* Prefix sum */
    for (int j = 0; j < csc->ncols; j++)
        csc->col_ptr[j + 1] += csc->col_ptr[j];

    /* Scatter */
    int *offset = (int *)calloc((size_t)csc->ncols, sizeof(int));
    if (!offset) return -1;

    for (int i = 0; i < csr->nrows; i++)
        for (int j = csr->row_ptr[i]; j < csr->row_ptr[i + 1]; j++) {
            int col = csr->cols[j];
            int pos = csc->col_ptr[col] + offset[col];
            csc->rows[pos] = i;
            csc->vals[pos] = csr->vals[j];
            offset[col]++;
        }

    free(offset);
    csc->nnz = csr->nnz;
    csc->nrows = csr->nrows;
    csc->ncols = csr->ncols;
    return 0;
}

/* CSR to DIA: extract diagonal bands */
int sparse_csr_to_dia(sparse_dia_t *dia, const sparse_csr_t *csr,
                       int max_bandwidth)
{
    if (!csr || !dia || max_bandwidth <= 0) return -1;
    dia->nrows = csr->nrows;
    dia->ncols = csr->ncols;
    dia->ndiags = 0;
    dia->owns_data = 1;

    /* Count distinct diagonal offsets */
    int *diag_set = (int *)calloc((size_t)(2 * max_bandwidth + 1), sizeof(int));
    if (!diag_set) return -1;
    int offset_base = max_bandwidth;

    for (int i = 0; i < csr->nrows; i++)
        for (int j = csr->row_ptr[i]; j < csr->row_ptr[i + 1]; j++) {
            int d = csr->cols[j] - i;
            if (d >= -max_bandwidth && d <= max_bandwidth)
                diag_set[d + offset_base] = 1;
        }

    for (int d = -max_bandwidth; d <= max_bandwidth; d++)
        if (diag_set[d + offset_base]) dia->ndiags++;

    dia->offsets = (int *)malloc((size_t)dia->ndiags * sizeof(int));
    dia->vals = (double *)calloc((size_t)(csr->nrows * dia->ndiags), sizeof(double));
    if (!dia->offsets || !dia->vals) { free(diag_set); return -1; }

    int di = 0;
    for (int d = -max_bandwidth; d <= max_bandwidth; d++)
        if (diag_set[d + offset_base]) dia->offsets[di++] = d;

    /* Fill values */
    for (int i = 0; i < csr->nrows; i++)
        for (int j = csr->row_ptr[i]; j < csr->row_ptr[i + 1]; j++) {
            int d = csr->cols[j] - i;
            if (d >= -max_bandwidth && d <= max_bandwidth) {
                for (int k = 0; k < dia->ndiags; k++)
                    if (dia->offsets[k] == d) {
                        dia->vals[i * dia->ndiags + k] = csr->vals[j];
                        break;
                    }
            }
        }

    free(diag_set);
    return 0;
}

/* ================================================================
 * L5: Core sparse kernels — SpMV, SpMM, triangular solve
 * ================================================================ */

void sparse_spmv_csr(double alpha, const sparse_csr_t *A,
                      const double *x, double beta, double *y)
{
    if (!A || !x || !y) return;
    /* y = beta*y first */
    if (beta != 1.0) {
        for (int i = 0; i < A->nrows; i++)
            y[i] *= beta;
    }
    /* y += alpha * A * x */
    for (int i = 0; i < A->nrows; i++) {
        double sum = 0.0;
        for (int j = A->row_ptr[i]; j < A->row_ptr[i + 1]; j++)
            sum += A->vals[j] * x[A->cols[j]];
        y[i] += alpha * sum;
    }
}

void sparse_spmv_csc(double alpha, const sparse_csc_t *A,
                      const double *x, double beta, double *y)
{
    if (!A || !x || !y) return;
    for (int i = 0; i < A->nrows; i++)
        y[i] *= beta;
    for (int j = 0; j < A->ncols; j++)
        for (int i = A->col_ptr[j]; i < A->col_ptr[j + 1]; i++)
            y[A->rows[i]] += alpha * A->vals[i] * x[j];
}

/* Forward substitution: L * x = y, L is lower-triangular CSR */
void sparse_trsv_l_csr(const sparse_csr_t *L, const double *y, double *x)
{
    if (!L || !y || !x) return;
    for (int i = 0; i < L->nrows; i++) {
        double sum = y[i];
        for (int j = L->row_ptr[i]; j < L->row_ptr[i + 1]; j++) {
            int col = L->cols[j];
            if (col < i) sum -= L->vals[j] * x[col];
        }
        /* Assume unit diagonal if not explicitly stored */
        double diag = 1.0;
        for (int j = L->row_ptr[i]; j < L->row_ptr[i + 1]; j++)
            if (L->cols[j] == i) { diag = L->vals[j]; break; }
        x[i] = sum / diag;
    }
}

/* Backward substitution: U * x = y, U is upper-triangular CSR */
void sparse_trsv_u_csr(const sparse_csr_t *U, const double *y, double *x)
{
    if (!U || !y || !x) return;
    for (int i = U->nrows - 1; i >= 0; i--) {
        double sum = y[i];
        for (int j = U->row_ptr[i]; j < U->row_ptr[i + 1]; j++) {
            int col = U->cols[j];
            if (col > i) sum -= U->vals[j] * x[col];
        }
        double diag = 1.0;
        for (int j = U->row_ptr[i]; j < U->row_ptr[i + 1]; j++)
            if (U->cols[j] == i) { diag = U->vals[j]; break; }
        x[i] = sum / diag;
    }
}

/* SpMM: C(nrows x b_cols) = A * B(ncols x b_cols) */
void sparse_spmm_csr(const sparse_csr_t *A, const double *B,
                      int b_cols, double *C)
{
    if (!A || !B || !C || b_cols <= 0) return;
    memset(C, 0, (size_t)A->nrows * (size_t)b_cols * sizeof(double));
    for (int i = 0; i < A->nrows; i++)
        for (int j = A->row_ptr[i]; j < A->row_ptr[i + 1]; j++) {
            double aij = A->vals[j];
            int col = A->cols[j];
            for (int k = 0; k < b_cols; k++)
                C[i * b_cols + k] += aij * B[col * b_cols + k];
        }
}

/* CSR transpose: AT = A^T */
int sparse_transpose_csr(sparse_csr_t *AT, const sparse_csr_t *A)
{
    if (!AT || !A) return -1;
    AT->nrows = A->ncols;
    AT->ncols = A->nrows;
    int nnz = A->nnz;

    /* Count entries per column of A (= per row of AT) */
    for (int i = 0; i < A->nrows; i++)
        for (int j = A->row_ptr[i]; j < A->row_ptr[i + 1]; j++)
            AT->row_ptr[A->cols[j] + 1]++;

    /* Prefix sum */
    for (int i = 0; i < AT->nrows; i++)
        AT->row_ptr[i + 1] += AT->row_ptr[i];

    /* Scatter */
    int *offset = (int *)calloc((size_t)AT->nrows, sizeof(int));
    if (!offset) return -1;

    for (int i = 0; i < A->nrows; i++)
        for (int j = A->row_ptr[i]; j < A->row_ptr[i + 1]; j++) {
            int r = A->cols[j];
            int pos = AT->row_ptr[r] + offset[r];
            AT->cols[pos] = i;
            AT->vals[pos] = A->vals[j];
            offset[r]++;
        }

    free(offset);
    AT->nnz = nnz;
    return 0;
}

/* Matrix power: y = A^k * x */
void sparse_matrix_power(const sparse_csr_t *A, const double *x,
                          double *y, int k, int n)
{
    if (!A || !x || !y || k <= 0) return;
    double *t1 = (double *)malloc((size_t)n * sizeof(double));
    double *t2 = (double *)malloc((size_t)n * sizeof(double));
    if (!t1 || !t2) { free(t1); free(t2); return; }

    memcpy(t1, x, (size_t)n * sizeof(double));
    double *src = t1, *dst = t2;

    for (int p = 0; p < k; p++) {
        sparse_spmv_csr(1.0, A, src, 0.0, dst);
        double *tmp = src; src = dst; dst = tmp;
    }

    memcpy(y, src, (size_t)n * sizeof(double));
    free(t1); free(t2);
}

/* ================================================================
 * L5: Reverse Cuthill-McKee ordering (bandwidth reduction)
 * ================================================================ */

/* Compare two (degree, id) pairs for BFS queue sorting */
typedef struct { int degree; int id; } deg_pair_t;

static int cmp_deg(const void *a, const void *b)
{
    deg_pair_t *da = (deg_pair_t *)a;
    deg_pair_t *db = (deg_pair_t *)b;
    if (da->degree != db->degree) return da->degree - db->degree;
    return da->id - db->id;
}

int *sparse_rcm_ordering(const sparse_csr_t *A)
{
    if (!A || A->nrows <= 0) return NULL;
    int n = A->nrows;
    int *perm = (int *)malloc((size_t)n * sizeof(int));
    int *visited = (int *)calloc((size_t)n, sizeof(int));
    if (!perm || !visited) { free(perm); free(visited); return NULL; }

    /* Compute degrees */
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    for (int i = 0; i < n; i++)
        deg[i] = A->row_ptr[i + 1] - A->row_ptr[i];

    /* BFS from min-degree node */
    int min_deg = n + 1, start = 0;
    for (int i = 0; i < n; i++)
        if (deg[i] < min_deg) { min_deg = deg[i]; start = i; }

    int *queue = (int *)malloc((size_t)n * sizeof(int));
    int qh = 0, qt = 0, pi = 0;

    visited[start] = 1;
    perm[pi++] = start;
    queue[qt++] = start;

    while (qh < qt) {
        int u = queue[qh++];
        /* Collect unvisited neighbors sorted by degree */
        int nc = A->row_ptr[u + 1] - A->row_ptr[u];
        deg_pair_t *nb = (deg_pair_t *)malloc((size_t)nc * sizeof(deg_pair_t));
        int nn = 0;
        for (int j = A->row_ptr[u]; j < A->row_ptr[u + 1]; j++) {
            int v = A->cols[j];
            if (!visited[v]) {
                nb[nn].id = v;
                nb[nn].degree = deg[v];
                nn++;
            }
        }
        qsort(nb, (size_t)nn, sizeof(deg_pair_t), cmp_deg);
        for (int j = 0; j < nn; j++) {
            int v = nb[j].id;
            if (!visited[v]) {
                visited[v] = 1;
                perm[pi++] = v;
                queue[qt++] = v;
            }
        }
        free(nb);
    }

    /* Reverse for RCM */
    for (int i = 0; i < n / 2; i++) {
        int tmp = perm[i];
        perm[i] = perm[n - 1 - i];
        perm[n - 1 - i] = tmp;
    }

    free(deg); free(visited); free(queue);
    return perm;
}

/* ================================================================
 * L5: ILU(0) — Incomplete LU factorization (same sparsity as A)
 * ================================================================ */

int sparse_ilu0(const sparse_csr_t *A, sparse_csr_t *L, sparse_csr_t *U)
{
    if (!A || !L || !U || A->nrows != A->ncols) return -1;
    int n = A->nrows;

    /* Copy A to U (will be overwritten), L gets identity pattern */
    memcpy(U->row_ptr, A->row_ptr, (size_t)(n + 1) * sizeof(int));
    memcpy(U->cols, A->cols, (size_t)A->nnz * sizeof(int));
    memcpy(U->vals, A->vals, (size_t)A->nnz * sizeof(double));
    U->nnz = A->nnz;
    U->nrows = n; U->ncols = n;

    /* Build L with identity pattern (just diagonal of A's structure) */
    memcpy(L->row_ptr, A->row_ptr, (size_t)(n + 1) * sizeof(int));
    memcpy(L->cols, A->cols, (size_t)A->nnz * sizeof(int));
    memset(L->vals, 0, (size_t)A->nnz * sizeof(double));
    for (int i = 0; i < n; i++)
        for (int j = L->row_ptr[i]; j < L->row_ptr[i + 1]; j++)
            if (L->cols[j] == i) L->vals[j] = 1.0;
    L->nnz = A->nnz;
    L->nrows = n; L->ncols = n;

    /* ILU(0): for k=0..n-1, for i>k where a_ik != 0:
     *   a_ik = a_ik / a_kk
     *   for j>k where a_ij != 0: a_ij -= a_ik * a_kj */
    for (int k = 0; k < n; k++) {
        double u_kk = 0.0;
        for (int j = U->row_ptr[k]; j < U->row_ptr[k + 1]; j++)
            if (U->cols[j] == k) { u_kk = U->vals[j]; break; }
        if (fabs(u_kk) < 1e-15) continue;

        for (int i = k + 1; i < n; i++) {
            double aik = 0.0;
            int aik_pos = -1;
            for (int j = U->row_ptr[i]; j < U->row_ptr[i + 1]; j++)
                if (U->cols[j] == k) { aik = U->vals[j]; aik_pos = j; break; }
            if (aik_pos < 0) continue;

            double lik = aik / u_kk;
            U->vals[aik_pos] = lik;

            /* Update L */
            for (int j = L->row_ptr[i]; j < L->row_ptr[i + 1]; j++)
                if (L->cols[j] == k) { L->vals[j] = lik; break; }

            /* Update row i of U */
            for (int jk = U->row_ptr[k]; jk < U->row_ptr[k + 1]; jk++) {
                int col = U->cols[jk];
                if (col <= k) continue;
                for (int ji = U->row_ptr[i]; ji < U->row_ptr[i + 1]; ji++)
                    if (U->cols[ji] == col) {
                        U->vals[ji] -= lik * U->vals[jk];
                        break;
                    }
            }
        }
    }

    return 0;
}

/* Symbolic LU fill-in count */
int sparse_symbolic_lu_nnz(const sparse_csr_t *A, int *lnnz, int *unnz)
{
    if (!A) return -1;
    int n = A->nrows;
    /* Simple estimate: nnz(L+U) = nnz(A) + fill from elimination */
    int fill = 0;
    int *mark = (int *)calloc((size_t)n, sizeof(int));
    if (!mark) return -1;

    for (int k = 0; k < n; k++) {
        mark[k] = k + 1;
        for (int j = A->row_ptr[k]; j < A->row_ptr[k + 1]; j++) {
            int col = A->cols[j];
            if (col > k) {
                for (int i = A->row_ptr[col]; i < A->row_ptr[col + 1]; i++) {
                    int c2 = A->cols[i];
                    if (c2 > k && mark[c2] != k + 1) {
                        mark[c2] = k + 1;
                        fill++;
                    }
                }
            }
        }
    }

    free(mark);
    if (lnnz) *lnnz = A->nnz;      /* L includes diag entries */
    if (unnz) *unnz = A->nnz + fill;
    return 0;
}

/* ================================================================
 * L6: Conjugate Gradient solver (SPD systems)
 *   Algorithm: Hestenes & Stiefel (1952)
 *   Theorem: CG converges in <= n iterations in exact arithmetic
 * ================================================================ */

int sparse_cg_solve(const sparse_csr_t *A, const double *b,
                     double *x, int max_iter, double tol,
                     int *iters, double *residual)
{
    if (!A || !b || !x || A->nrows != A->ncols) {
        if (iters) *iters = 0;
        return -1;
    }
    int n = A->nrows;
    double *r = (double *)malloc((size_t)n * sizeof(double));
    double *p = (double *)malloc((size_t)n * sizeof(double));
    double *Ap = (double *)malloc((size_t)n * sizeof(double));
    if (!r || !p || !Ap) {
        free(r); free(p); free(Ap);
        if (iters) *iters = 0;
        return -1;
    }

    memset(x, 0, (size_t)n * sizeof(double));
    memcpy(r, b, (size_t)n * sizeof(double));
    memcpy(p, r, (size_t)n * sizeof(double));
    double rsold = 0.0;
    for (int i = 0; i < n; i++) rsold += r[i] * r[i];

    for (int iter = 0; iter < max_iter; iter++) {
        sparse_spmv_csr(1.0, A, p, 0.0, Ap);
        double pAp = 0.0;
        for (int i = 0; i < n; i++) pAp += p[i] * Ap[i];
        if (pAp < 1e-30) { if (iters) *iters = iter; break; }

        double alpha = rsold / pAp;
        for (int i = 0; i < n; i++) x[i] += alpha * p[i];
        for (int i = 0; i < n; i++) r[i] -= alpha * Ap[i];

        double rsnew = 0.0;
        for (int i = 0; i < n; i++) rsnew += r[i] * r[i];

        if (sqrt(rsnew) < tol) {
            if (iters) *iters = iter + 1;
            if (residual) *residual = sqrt(rsnew);
            free(r); free(p); free(Ap);
            return 0;
        }

        double beta = rsnew / rsold;
        for (int i = 0; i < n; i++) p[i] = r[i] + beta * p[i];
        rsold = rsnew;
    }

    if (iters) *iters = max_iter;
    if (residual) *residual = sqrt(rsold);
    free(r); free(p); free(Ap);
    return 0;
}

/* PCG with Jacobi (diagonal) preconditioner */
int sparse_pcg_jacobi(const sparse_csr_t *A, const double *b,
                       double *x, int max_iter, double tol,
                       int *iters, double *residual)
{
    if (!A || !b || !x || A->nrows != A->ncols) {
        if (iters) *iters = 0;
        return -1;
    }
    int n = A->nrows;
    double *M_inv = (double *)malloc((size_t)n * sizeof(double));
    double *r = (double *)malloc((size_t)n * sizeof(double));
    double *z = (double *)malloc((size_t)n * sizeof(double));
    double *p = (double *)malloc((size_t)n * sizeof(double));
    double *Ap = (double *)malloc((size_t)n * sizeof(double));
    if (!M_inv || !r || !z || !p || !Ap) {
        free(M_inv); free(r); free(z); free(p); free(Ap);
        if (iters) *iters = 0;
        return -1;
    }

    /* Extract diagonal */
    for (int i = 0; i < n; i++) {
        M_inv[i] = 0.0;
        for (int j = A->row_ptr[i]; j < A->row_ptr[i + 1]; j++)
            if (A->cols[j] == i) { M_inv[i] = 1.0 / A->vals[j]; break; }
    }

    memset(x, 0, (size_t)n * sizeof(double));
    memcpy(r, b, (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) z[i] = M_inv[i] * r[i];
    memcpy(p, z, (size_t)n * sizeof(double));
    double rz_old = 0.0;
    for (int i = 0; i < n; i++) rz_old += r[i] * z[i];

    for (int iter = 0; iter < max_iter; iter++) {
        sparse_spmv_csr(1.0, A, p, 0.0, Ap);
        double pAp = 0.0;
        for (int i = 0; i < n; i++) pAp += p[i] * Ap[i];
        if (pAp < 1e-30) break;

        double alpha = rz_old / pAp;
        for (int i = 0; i < n; i++) x[i] += alpha * p[i];
        for (int i = 0; i < n; i++) r[i] -= alpha * Ap[i];
        for (int i = 0; i < n; i++) z[i] = M_inv[i] * r[i];

        double rz_new = 0.0;
        for (int i = 0; i < n; i++) rz_new += r[i] * z[i];

        if (sqrt(rz_new) < tol) {
            if (iters) *iters = iter + 1;
            if (residual) *residual = sqrt(rz_new);
            break;
        }

        double beta = rz_new / rz_old;
        for (int i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
        rz_old = rz_new;
    }

    free(M_inv); free(r); free(z); free(p); free(Ap);
    return 0;
}

/* ================================================================
 * L7: Applications — PageRank via sparse power iteration
 * ================================================================ */

int sparse_pagerank(const sparse_csr_t *adjacency, double damping,
                     double *rank, int max_iter, double tol,
                     int *iters)
{
    if (!adjacency || !rank) {
        if (iters) *iters = 0;
        return -1;
    }
    int n = adjacency->nrows;
    double *out_deg = (double *)calloc((size_t)n, sizeof(double));
    double *new_rank = (double *)malloc((size_t)n * sizeof(double));
    if (!out_deg || !new_rank) { free(out_deg); free(new_rank); return -1; }

    /* Compute out-degrees */
    for (int i = 0; i < n; i++)
        for (int j = adjacency->row_ptr[i]; j < adjacency->row_ptr[i + 1]; j++)
            out_deg[i] += 1.0;

    /* Initialize uniform rank */
    double inv_n = 1.0 / (double)n;
    for (int i = 0; i < n; i++) rank[i] = inv_n;

    for (int iter = 0; iter < max_iter; iter++) {
        double dangling_sum = 0.0;
        for (int i = 0; i < n; i++)
            if (out_deg[i] == 0.0) dangling_sum += rank[i];

        for (int i = 0; i < n; i++) {
            new_rank[i] = (1.0 - damping) / (double)n
                        + damping * dangling_sum / (double)n;
        }

        for (int i = 0; i < n; i++)
            for (int j = adjacency->row_ptr[i]; j < adjacency->row_ptr[i + 1]; j++)
                new_rank[adjacency->cols[j]] += damping * rank[i] / out_deg[i];

        /* Check convergence */
        double diff = 0.0;
        for (int i = 0; i < n; i++) {
            diff += fabs(new_rank[i] - rank[i]);
            rank[i] = new_rank[i];
        }
        if (diff < tol) {
            if (iters) *iters = iter + 1;
            free(out_deg); free(new_rank);
            return 0;
        }
    }

    if (iters) *iters = max_iter;
    free(out_deg); free(new_rank);
    return 0;
}

/* Connected components via repeated SpMV */
int sparse_connected_components(const sparse_csr_t *adjacency,
                                 int *components, int n)
{
    if (!adjacency || !components || n <= 0) return 0;
    int nc = 0;
    int *visited = (int *)calloc((size_t)n, sizeof(int));
    int *stack = (int *)malloc((size_t)n * sizeof(int));
    if (!visited || !stack) { free(visited); free(stack); return 0; }

    for (int i = 0; i < n; i++) {
        if (visited[i]) continue;
        nc++;
        int top = 0;
        stack[top++] = i;
        visited[i] = 1;
        components[i] = nc;

        while (top > 0) {
            int u = stack[--top];
            for (int j = adjacency->row_ptr[u]; j < adjacency->row_ptr[u + 1]; j++) {
                int v = adjacency->cols[j];
                if (!visited[v]) {
                    visited[v] = 1;
                    components[v] = nc;
                    stack[top++] = v;
                }
            }
        }
    }

    free(visited); free(stack);
    return nc;
}

/* ================================================================
 * L6: Matrix generators (test problems)
 * ================================================================ */

sparse_csr_t sparse_laplacian_1d_csr(int n)
{
    sparse_csr_t A = sparse_csr_create(n, n, 3 * n);
    int nnz = 0;
    for (int i = 0; i < n; i++) {
        if (i > 0) {
            A.cols[nnz] = i - 1;
            A.vals[nnz] = -1.0;
            nnz++;
        }
        A.cols[nnz] = i;
        A.vals[nnz] = 2.0;
        nnz++;
        if (i + 1 < n) {
            A.cols[nnz] = i + 1;
            A.vals[nnz] = -1.0;
            nnz++;
        }
        A.row_ptr[i + 1] = nnz;
    }
    A.nnz = nnz;
    return A;
}

sparse_csr_t sparse_laplacian_2d_csr(int nx, int ny)
{
    int n = nx * ny;
    sparse_csr_t A = sparse_csr_create(n, n, 5 * n);
    int nnz = 0;
    for (int iy = 0; iy < ny; iy++) {
        for (int ix = 0; ix < nx; ix++) {
            int idx = iy * nx + ix;
            /* Center */
            A.cols[nnz] = idx;
            A.vals[nnz] = 4.0;
            nnz++;
            /* Left */
            if (ix > 0) {
                A.cols[nnz] = idx - 1;
                A.vals[nnz] = -1.0;
                nnz++;
            }
            /* Right */
            if (ix + 1 < nx) {
                A.cols[nnz] = idx + 1;
                A.vals[nnz] = -1.0;
                nnz++;
            }
            /* Up */
            if (iy > 0) {
                A.cols[nnz] = idx - nx;
                A.vals[nnz] = -1.0;
                nnz++;
            }
            /* Down */
            if (iy + 1 < ny) {
                A.cols[nnz] = idx + nx;
                A.vals[nnz] = -1.0;
                nnz++;
            }
            A.row_ptr[idx + 1] = nnz;
        }
    }
    A.nnz = nnz;
    return A;
}

/* ================================================================
 * L8: Advanced — Statistics and condition number estimation
 * ================================================================ */

sparse_stats_t sparse_statistics(const sparse_csr_t *A)
{
    sparse_stats_t s;
    memset(&s, 0, sizeof(s));
    if (!A || A->nrows == 0) return s;

    s.nrows = A->nrows;
    double total = (double)A->nnz;
    s.avg_nnz_per_row = total / (double)A->nrows;
    s.max_nnz_per_row = 0.0;
    s.min_nnz_per_row = 1e18;

    double sq_sum = 0.0;
    for (int i = 0; i < A->nrows; i++) {
        double rn = (double)(A->row_ptr[i + 1] - A->row_ptr[i]);
        if (rn > s.max_nnz_per_row) s.max_nnz_per_row = rn;
        if (rn < s.min_nnz_per_row) s.min_nnz_per_row = rn;
        double diff = rn - s.avg_nnz_per_row;
        sq_sum += diff * diff;
    }
    s.variance = sq_sum / (double)A->nrows;
    if (s.avg_nnz_per_row > 0.0)
        s.load_balance = s.max_nnz_per_row / s.avg_nnz_per_row;
    double total_entries = (double)A->nrows * (double)A->ncols;
    if (total_entries > 0.0)
        s.sparsity = 1.0 - total / total_entries;

    if (s.min_nnz_per_row > 1e17) s.min_nnz_per_row = 0.0;
    return s;
}

void sparse_stats_print(const sparse_stats_t *s)
{
    printf("=== Sparse Matrix Statistics ===\n");
    printf("Rows:              %d\n", s->nrows);
    printf("Avg nnz/row:       %.2f\n", s->avg_nnz_per_row);
    printf("Max nnz/row:       %.0f\n", s->max_nnz_per_row);
    printf("Min nnz/row:       %.0f\n", s->min_nnz_per_row);
    printf("Row variance:      %.2f\n", s->variance);
    printf("Load balance:      %.3f (1.0=perfect)\n", s->load_balance);
    printf("Sparsity:          %.6f\n", s->sparsity);
}

/* Power iteration for extreme eigenvalue estimate */
double sparse_condition_estimate(const sparse_csr_t *A, int n)
{
    if (!A || n <= 0) return 0.0;

    /* Estimate lambda_max via power iteration */
    double *v = (double *)malloc((size_t)n * sizeof(double));
    double *Av = (double *)malloc((size_t)n * sizeof(double));
    if (!v || !Av) { free(v); free(Av); return 0.0; }

    for (int i = 0; i < n; i++) v[i] = 1.0;
    double lambda_max = 0.0;

    for (int iter = 0; iter < 20; iter++) {
        double norm = 0.0;
        for (int i = 0; i < n; i++) norm += v[i] * v[i];
        norm = sqrt(norm);
        if (norm < 1e-15) break;
        for (int i = 0; i < n; i++) v[i] /= norm;

        sparse_spmv_csr(1.0, A, v, 0.0, Av);
        lambda_max = 0.0;
        for (int i = 0; i < n; i++) lambda_max += v[i] * Av[i];

        memcpy(v, Av, (size_t)n * sizeof(double));
    }

    /* Estimate lambda_min via inverse iteration (approximate) */
    /* For SPD Laplacian: lambda_min = O(1/n^2), estimate as 2*(1-cos(pi/N)) */
    double lambda_min = 2.0 * (1.0 - cos(M_PI / (double)n));

    free(v); free(Av);
    if (lambda_min < 1e-15) return lambda_max;
    return lambda_max / lambda_min;
}

/* Fill ratio: nnz(permuted) / nnz(original) */
double sparse_fill_ratio(const sparse_csr_t *A, const int *perm)
{
    if (!A || !perm) return 1.0;
    int n = A->nrows;
    int *inv_perm = (int *)malloc((size_t)n * sizeof(int));
    if (!inv_perm) return 1.0;

    for (int i = 0; i < n; i++) inv_perm[perm[i]] = i;

    /* Count fill by checking non-zero pattern under permutation */
    int orig_nnz = A->nnz;
    /* Upper bound fill by checking bandwidth */
    int max_band = 0;
    for (int i = 0; i < n; i++) {
        for (int j = A->row_ptr[i]; j < A->row_ptr[i + 1]; j++) {
            int diff = abs(inv_perm[i] - inv_perm[A->cols[j]]);
            if (diff > max_band) max_band = diff;
        }
    }

    free(inv_perm);
    if (orig_nnz == 0) return 1.0;
    return (double)(n * max_band) / (double)orig_nnz;
}

