#ifndef SPARSE_MATRIX_H
#define SPARSE_MATRIX_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Sparse format tags ──────────────────────────────────────── */

typedef enum {
    SPARSE_CSR,
    SPARSE_COO,
    SPARSE_CSC,
    SPARSE_DIA,
    SPARSE_ELLPACK
} sparse_format_t;

/* ── CSR (Compressed Sparse Row) ─────────────────────────────── */

typedef struct {
    int     nrows, ncols;
    int     nnz;        /* number of non-zeros */
    int    *row_ptr;    /* size nrows+1 */
    int    *col_idx;    /* size nnz */
    double *values;     /* size nnz */
} csr_matrix_t;

void csr_create (csr_matrix_t *mat, int nrows, int ncols, int nnz);
void csr_destroy(csr_matrix_t *mat);
void csr_print  (const csr_matrix_t *mat);

/* ── COO (Coordinate / triplet) ──────────────────────────────── */

typedef struct {
    int     nrows, ncols, nnz;
    int    *row;
    int    *col;
    double *val;
} coo_matrix_t;

void coo_to_csr(const coo_matrix_t *coo, csr_matrix_t *csr);
void csr_to_coo(const csr_matrix_t *csr, coo_matrix_t *coo);

/* ── CSC (Compressed Sparse Column) ──────────────────────────── */

typedef struct {
    int     nrows, ncols, nnz;
    int    *col_ptr;
    int    *row_idx;
    double *values;
} csc_matrix_t;

void csr_to_csc(const csr_matrix_t *csr, csc_matrix_t *csc);

/* ── SpMV: y = alpha*A*x + beta*y  (CSR × dense) ────────────── */

void spmv_csr(double alpha, const csr_matrix_t *A,
              const double *x, double beta, double *y);

/* ── SpGEMM: C = A * B  (Gustavson's algorithm) ──────────────── */

void spgemm_gustavson(const csr_matrix_t *A, const csr_matrix_t *B,
                      csr_matrix_t *C);

/* ── Sparse triangular solve (CSR, lower/upper) ──────────────── */

void sparse_trsv_csr(const csr_matrix_t *L, double *x,
                     int uplo, int unit_diag);

/* ── Reordering: Reverse Cuthill-McKee ───────────────────────── */

void rcm_ordering(const csr_matrix_t *A, int *perm, int *iperm);

/* ── Diagonal / block structure detection ────────────────────── */

int  is_diagonal    (const csr_matrix_t *A);
int  is_block_tridiag(const csr_matrix_t *A, int block_size);

/* ── GPU-friendly ELLPACK format ─────────────────────────────── */

typedef struct {
    int     nrows, ncols, max_nz_per_row;
    int    *col_idx;
    double *values;
} ellpack_matrix_t;

void csr_to_ellpack(const csr_matrix_t *csr, ellpack_matrix_t *ell);
void ellpack_destroy(ellpack_matrix_t *ell);

#ifdef __cplusplus
}
#endif

#endif /* SPARSE_MATRIX_H */
