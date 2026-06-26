#include "sparse_matrix.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

/* ── CSR create / destroy / print ────────────────────────────── */

void csr_create(csr_matrix_t *mat, int nrows, int ncols, int nnz)
{
    mat->nrows   = nrows;
    mat->ncols   = ncols;
    mat->nnz     = nnz;
    mat->row_ptr = (int*)    calloc(nrows + 1, sizeof(int));
    mat->col_idx = (int*)    malloc(nnz * sizeof(int));
    mat->values  = (double*) malloc(nnz * sizeof(double));
}

void csr_destroy(csr_matrix_t *mat)
{
    free(mat->row_ptr);
    free(mat->col_idx);
    free(mat->values);
    mat->row_ptr = NULL;
    mat->col_idx = NULL;
    mat->values  = NULL;
    mat->nnz = 0;
}

void csr_print(const csr_matrix_t *mat)
{
    printf("CSR: %d x %d, nnz=%d\n", mat->nrows, mat->ncols, mat->nnz);
    printf("row_ptr:");
    for (int i = 0; i <= mat->nrows; i++) printf(" %d", mat->row_ptr[i]);
    printf("\ncol_idx:");
    for (int i = 0; i < mat->nnz; i++) printf(" %d", mat->col_idx[i]);
    printf("\nvalues: ");
    for (int i = 0; i < mat->nnz; i++) printf(" %.3f", mat->values[i]);
    printf("\n");
}

/* ── COO ↔ CSR ───────────────────────────────────────────────── */

void coo_to_csr(const coo_matrix_t *coo, csr_matrix_t *csr)
{
    csr_create(csr, coo->nrows, coo->ncols, coo->nnz);

    for (int i = 0; i < coo->nnz; i++)
        csr->row_ptr[coo->row[i] + 1]++;

    for (int i = 0; i < csr->nrows; i++)
        csr->row_ptr[i + 1] += csr->row_ptr[i];

    int *ws = (int*)calloc(csr->nrows, sizeof(int));
    for (int k = 0; k < coo->nnz; k++) {
        int r = coo->row[k];
        int pos = csr->row_ptr[r] + ws[r];
        csr->col_idx[pos] = coo->col[k];
        csr->values[pos]  = coo->val[k];
        ws[r]++;
    }
    free(ws);
}

void csr_to_coo(const csr_matrix_t *csr, coo_matrix_t *coo)
{
    coo->nrows = csr->nrows;
    coo->ncols = csr->ncols;
    coo->nnz   = csr->nnz;
    coo->row   = (int*)    malloc(coo->nnz * sizeof(int));
    coo->col   = (int*)    malloc(coo->nnz * sizeof(int));
    coo->val   = (double*) malloc(coo->nnz * sizeof(double));
    int k = 0;
    for (int i = 0; i < csr->nrows; i++)
        for (int jj = csr->row_ptr[i]; jj < csr->row_ptr[i+1]; jj++) {
            coo->row[k] = i;
            coo->col[k] = csr->col_idx[jj];
            coo->val[k] = csr->values[jj];
            k++;
        }
}

/* ── CSR → CSC ───────────────────────────────────────────────── */

void csr_to_csc(const csr_matrix_t *csr, csc_matrix_t *csc)
{
    csc->nrows  = csr->nrows;
    csc->ncols  = csr->ncols;
    csc->nnz    = csr->nnz;
    csc->col_ptr = (int*)    calloc(csc->ncols + 1, sizeof(int));
    csc->row_idx = (int*)    malloc(csc->nnz * sizeof(int));
    csc->values  = (double*) malloc(csc->nnz * sizeof(double));

    for (int i = 0; i < csr->nnz; i++)
        csc->col_ptr[csr->col_idx[i] + 1]++;

    for (int j = 0; j < csc->ncols; j++)
        csc->col_ptr[j + 1] += csc->col_ptr[j];

    int *ws = (int*)calloc(csc->ncols, sizeof(int));
    for (int i = 0; i < csr->nrows; i++)
        for (int jj = csr->row_ptr[i]; jj < csr->row_ptr[i+1]; jj++) {
            int col = csr->col_idx[jj];
            int pos = csc->col_ptr[col] + ws[col];
            csc->row_idx[pos] = i;
            csc->values[pos]  = csr->values[jj];
            ws[col]++;
        }
    free(ws);
}

/* ── SpMV: y = alpha*A*x + beta*y ────────────────────────────── */

void spmv_csr(double alpha, const csr_matrix_t *A,
              const double *x, double beta, double *y)
{
    for (int i = 0; i < A->nrows; i++) {
        double sum = 0.0;
        for (int jj = A->row_ptr[i]; jj < A->row_ptr[i+1]; jj++)
            sum += A->values[jj] * x[A->col_idx[jj]];
        y[i] = beta * y[i] + alpha * sum;
    }
}

/* ── SpGEMM: Gustavson ───────────────────────────────────────── */

void spgemm_gustavson(const csr_matrix_t *A, const csr_matrix_t *B,
                      csr_matrix_t *C)
{
    int m = A->nrows;
    int n = B->ncols;
    int *nnz_per_row = (int*)calloc(m, sizeof(int));
    int *marks = (int*)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) marks[i] = -1;

    /* First pass: count nnz */
    for (int i = 0; i < m; i++) {
        for (int ja = A->row_ptr[i]; ja < A->row_ptr[i+1]; ja++) {
            int ka = A->col_idx[ja];
            double av = A->values[ja];
            for (int jb = B->row_ptr[ka]; jb < B->row_ptr[ka+1]; jb++) {
                int kb = B->col_idx[jb];
                if (marks[kb] != i) {
                    marks[kb] = i;
                    nnz_per_row[i]++;
                }
            }
        }
    }

    int total_nnz = 0;
    for (int i = 0; i < m; i++) total_nnz += nnz_per_row[i];

    csr_create(C, m, n, total_nnz);
    C->row_ptr[0] = 0;
    for (int i = 0; i < m; i++)
        C->row_ptr[i + 1] = C->row_ptr[i] + nnz_per_row[i];

    double *row_val = (double*)calloc(n, sizeof(double));
    for (int i = 0; i < n; i++) marks[i] = -1;

    /* Second pass: fill values */
    int pos = 0;
    for (int i = 0; i < m; i++) {
        for (int ja = A->row_ptr[i]; ja < A->row_ptr[i+1]; ja++) {
            int ka = A->col_idx[ja];
            double av = A->values[ja];
            for (int jb = B->row_ptr[ka]; jb < B->row_ptr[ka+1]; jb++) {
                int kb = B->col_idx[jb];
                if (marks[kb] < C->row_ptr[i]) {
                    marks[kb] = pos;
                    C->col_idx[pos] = kb;
                    C->values[pos] = av * B->values[jb];
                    pos++;
                } else {
                    C->values[marks[kb]] += av * B->values[jb];
                }
            }
        }
    }

    free(nnz_per_row);
    free(marks);
    free(row_val);
}

/* ── Sparse triangular solve (CSR, forward/back) ─────────────── */

void sparse_trsv_csr(const csr_matrix_t *L, double *x,
                     int uplo, int unit_diag)
{
    if (uplo == 0) {
        /* Lower: forward */
        for (int i = 0; i < L->nrows; i++) {
            for (int jj = L->row_ptr[i]; jj < L->row_ptr[i+1]; jj++) {
                int j = L->col_idx[jj];
                if (j < i) x[i] -= L->values[jj] * x[j];
                else if (j == i && !unit_diag) {
                    x[i] /= L->values[jj];
                    break;
                }
            }
        }
    } else {
        /* Upper: backward */
        for (int i = L->nrows - 1; i >= 0; i--) {
            for (int jj = L->row_ptr[i]; jj < L->row_ptr[i+1]; jj++) {
                int j = L->col_idx[jj];
                if (j > i) x[i] -= L->values[jj] * x[j];
                else if (j == i && !unit_diag) {
                    x[i] /= L->values[jj];
                }
            }
        }
    }
}

/* ── Reverse Cuthill-McKee (RCB) ─────────────────────────────── */

typedef struct { int *queue; int head, tail; } queue_t;

static void queue_init(queue_t *q, int n)
{ q->queue = (int*)malloc(n * sizeof(int)); q->head = q->tail = 0; }
static void queue_push(queue_t *q, int v) { q->queue[q->tail++] = v; }
static int  queue_pop (queue_t *q)        { return q->queue[q->head++]; }
static int  queue_empty(queue_t *q)       { return q->head == q->tail; }

void rcm_ordering(const csr_matrix_t *A, int *perm, int *iperm)
{
    int n = A->nrows;
    int *degree = (int*)calloc(n, sizeof(int));
    int *visited = (int*)calloc(n, sizeof(int));
    for (int i = 0; i < n; i++)
        degree[i] = A->row_ptr[i+1] - A->row_ptr[i];

    queue_t q;
    queue_init(&q, n);

    int rcm_idx = n - 1;

    for (int src = 0; src < n; src++) {
        if (visited[src]) continue;

        queue_push(&q, src);
        visited[src] = 1;

        while (!queue_empty(&q)) {
            int v = queue_pop(&q);
            perm[rcm_idx--] = v;

            for (int jj = A->row_ptr[v]; jj < A->row_ptr[v+1]; jj++) {
                int u = A->col_idx[jj];
                if (!visited[u]) {
                    visited[u] = 1;
                    queue_push(&q, u);
                }
            }
        }
    }

    for (int i = 0; i < n; i++) iperm[perm[i]] = i;

    free(degree);
    free(visited);
    free(q.queue);
}

/* ── Diagonal / block structure detection ────────────────────── */

int is_diagonal(const csr_matrix_t *A)
{
    for (int i = 0; i < A->nrows; i++)
        for (int jj = A->row_ptr[i]; jj < A->row_ptr[i+1]; jj++)
            if (A->col_idx[jj] != i) return 0;
    return 1;
}

int is_block_tridiag(const csr_matrix_t *A, int block_size)
{
    int n = A->nrows;
    int bs = block_size;
    for (int i = 0; i < n; i++) {
        int bi = i / bs;
        for (int jj = A->row_ptr[i]; jj < A->row_ptr[i+1]; jj++) {
            int bj = A->col_idx[jj] / bs;
            if (bj < bi - 1 || bj > bi + 1) return 0;
        }
    }
    return 1;
}

/* ── ELLPACK (GPU-friendly) ──────────────────────────────────── */

void csr_to_ellpack(const csr_matrix_t *csr, ellpack_matrix_t *ell)
{
    ell->nrows = csr->nrows;
    ell->ncols = csr->ncols;
    ell->max_nz_per_row = 0;
    for (int i = 0; i < csr->nrows; i++) {
        int rnz = csr->row_ptr[i+1] - csr->row_ptr[i];
        if (rnz > ell->max_nz_per_row) ell->max_nz_per_row = rnz;
    }

    int total = ell->nrows * ell->max_nz_per_row;
    ell->col_idx = (int*)    malloc(total * sizeof(int));
    ell->values  = (double*) calloc(total, sizeof(double));

    for (int i = 0; i < csr->nrows; i++) {
        int jj = csr->row_ptr[i];
        int end = csr->row_ptr[i+1];
        int k = 0;
        for (; jj < end; jj++, k++) {
            ell->col_idx[i + k * ell->nrows] = csr->col_idx[jj];
            ell->values [i + k * ell->nrows] = csr->values[jj];
        }
        for (; k < ell->max_nz_per_row; k++) {
            ell->col_idx[i + k * ell->nrows] = -1;
            ell->values [i + k * ell->nrows] = 0.0;
        }
    }
}

void ellpack_destroy(ellpack_matrix_t *ell)
{
    free(ell->col_idx);
    free(ell->values);
    ell->col_idx = NULL;
    ell->values  = NULL;
}
