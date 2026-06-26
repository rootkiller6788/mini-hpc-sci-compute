#ifndef SPARSE_OPS_H
#define SPARSE_OPS_H

#include <stddef.h>
#include <stdint.h>

#define SPARSE_MAX_FORMATS 6

typedef enum {
    SPARSE_FMT_CSR,
    SPARSE_FMT_CSC,
    SPARSE_FMT_COO,
    SPARSE_FMT_DIA,
    SPARSE_FMT_ELL,
    SPARSE_FMT_HYB
} sparse_format_t;

typedef struct {
    int nrows, ncols, nnz;
    int *row_ptr;
    int *cols;
    double *vals;
    int owns_data;
} sparse_csr_t;

typedef struct {
    int nrows, ncols, nnz;
    int *col_ptr;
    int *rows;
    double *vals;
    int owns_data;
} sparse_csc_t;

typedef struct {
    int nrows, ncols, nnz;
    int *row_idx;
    int *col_idx;
    double *vals;
    int owns_data;
} sparse_coo_t;

typedef struct {
    int nrows, ncols, ndiags;
    int *offsets;
    double *vals;
    int owns_data;
} sparse_dia_t;

typedef struct {
    int nrows, ncols, max_nnz_per_row;
    int *cols;
    double *vals;
    int owns_data;
} sparse_ell_t;

typedef struct {
    sparse_format_t format;
    union {
        sparse_csr_t csr;
        sparse_csc_t csc;
        sparse_coo_t coo;
        sparse_dia_t dia;
        sparse_ell_t ell;
    } data;
} sparse_matrix_t;

typedef struct {
    int nrows, ncols, nnz;
    int is_symmetric;
    int is_pattern;
} sparse_mm_info_t;

typedef struct {
    double gflops;
    double bandwidth_gbs;
    double elapsed_sec;
    double ai;
    int nrows;
    int nnz;
} sparse_bench_t;

typedef struct {
    int nrows;
    double avg_nnz_per_row;
    double max_nnz_per_row;
    double min_nnz_per_row;
    double variance;
    double load_balance;
    double sparsity;
} sparse_stats_t;

sparse_csr_t sparse_csr_create(int nrows, int ncols, int nnz_max);
void sparse_csr_free(sparse_csr_t *mat);
sparse_csc_t sparse_csc_create(int nrows, int ncols, int nnz_max);
void sparse_csc_free(sparse_csc_t *mat);
sparse_coo_t sparse_coo_create(int nrows, int ncols, int nnz_max);
void sparse_coo_free(sparse_coo_t *mat);

int sparse_coo_to_csr(sparse_csr_t *csr, const sparse_coo_t *coo);
int sparse_csr_to_csc(sparse_csc_t *csc, const sparse_csr_t *csr);
int sparse_csr_to_dia(sparse_dia_t *dia, const sparse_csr_t *csr, int max_bandwidth);

void sparse_spmv_csr(double alpha, const sparse_csr_t *A, const double *x, double beta, double *y);
void sparse_spmv_csc(double alpha, const sparse_csc_t *A, const double *x, double beta, double *y);
void sparse_trsv_l_csr(const sparse_csr_t *L, const double *y, double *x);
void sparse_trsv_u_csr(const sparse_csr_t *U, const double *y, double *x);
void sparse_spmm_csr(const sparse_csr_t *A, const double *B, int b_cols, double *C);
int sparse_transpose_csr(sparse_csr_t *AT, const sparse_csr_t *A);
void sparse_matrix_power(const sparse_csr_t *A, const double *x, double *y, int k, int n);
int *sparse_rcm_ordering(const sparse_csr_t *A);
int sparse_symbolic_lu_nnz(const sparse_csr_t *A, int *lnnz, int *unnz);
int sparse_ilu0(const sparse_csr_t *A, sparse_csr_t *L, sparse_csr_t *U);

int sparse_cg_solve(const sparse_csr_t *A, const double *b, double *x, int max_iter, double tol, int *iters, double *residual);
int sparse_pcg_jacobi(const sparse_csr_t *A, const double *b, double *x, int max_iter, double tol, int *iters, double *residual);

int sparse_pagerank(const sparse_csr_t *adjacency, double damping, double *rank, int max_iter, double tol, int *iters);
int sparse_connected_components(const sparse_csr_t *adjacency, int *components, int n);

sparse_stats_t sparse_statistics(const sparse_csr_t *A);
void sparse_stats_print(const sparse_stats_t *s);
sparse_csr_t sparse_laplacian_2d_csr(int nx, int ny);
sparse_csr_t sparse_laplacian_1d_csr(int n);
double sparse_condition_estimate(const sparse_csr_t *A, int n);
double sparse_fill_ratio(const sparse_csr_t *A, const int *perm);

#endif
