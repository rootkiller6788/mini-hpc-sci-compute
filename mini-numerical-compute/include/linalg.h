#ifndef LINALG_H
#define LINALG_H

/*
 * mini-linalg — Numerical Linear Algebra (C99)
 *
 * Knowledge Coverage:
 *   L1: Matrix/CSRMatrix/EigenResult/SVDResult structs, operation APIs
 *   L2: BLAS-1/2/3 (daxpy, ddot, dnrm2, dgemv, dgemm), matrix norms
 *   L3: CSR sparse format, LU with partial pivoting dataflow
 *   L4: Condition number κ(A) (Hager's estimator), Gershgorin disc theorem,
 *        backward error ||r||/||b||
 *   L5: LU (partial pivot), Cholesky LLᵀ, QR (Householder),
 *        Power/Inverse iteration, QR algorithm (Francis shift),
 *        Golub-Reinsch SVD
 */

/* ──── L1: Core data structures ──── */

/** Dense matrix, row-major: A[i*n + j] = A(i,j) */
typedef struct {
    int     m, n;
    double *data;
} Matrix;

/** Compressed Sparse Row: val[k]=nonzero, col[k]=column idx,
 *  row_ptr[i] = start offset for row i (size m+1). */
typedef struct {
    int     m, n, nnz;
    double *val;
    int    *col;
    int    *row_ptr;
} CSRMatrix;

/** Eigen decomposition result.
 *  re/im: eigenvalues (size n), vectors: column-major n×n (NULL if skipped). */
typedef struct {
    int     n;
    double *re, *im;
    double *vectors;
} EigenResult;

/** SVD result. S: singular values (size min(m,n)).
 *  U: m×m column-major, Vt: n×n row-major.  Set U/Vt to NULL for economy. */
typedef struct {
    int     m, n;
    double *S, *U, *Vt;
} SVDResult;

/* ──── L2: BLAS-1 (vector-vector) ──── */

/** y := α·x + y  — DAXPY, O(n) */
void blas_daxpy(int n, double alpha, const double* x, double* y);

/** dot := ∑ x[i]·y[i]  — DDOT, O(n) */
double blas_ddot(int n, const double* x, const double* y);

/** ||x||₂ = sqrt(∑ x[i]²)  — DNRM2, O(n) */
double blas_dnrm2(int n, const double* x);

/** scale x by α in-place, O(n) */
void blas_dscal(int n, double alpha, double* x);

/* ──── L2: BLAS-2 (matrix-vector) ──── */

/** y := α·A[m×n]·x + β·y  — DGEMV, O(mn) */
void blas_dgemv(int m, int n, double alpha, const double* A,
                const double* x, double beta, double* y);

/* ──── L2: BLAS-3 (matrix-matrix) ──── */

/** C := α·A[m×k]·B[k×n] + β·C  all row-major — DGEMM, O(mnk) */
void blas_dgemm(int m, int n, int k, double alpha,
                const double* A, const double* B, double beta, double* C);

/* ──── L4: Matrix norms and condition ──── */

/** Frobenius norm ||A||_F = sqrt(∑aᵢⱼ²), O(mn) */
double mat_frobenius_norm(int m, int n, const double* A);

/** Infinity norm ||A||_∞ = max_i ∑_j |aᵢⱼ|, O(mn) */
double mat_infnorm(int m, int n, const double* A);

/** 1-norm ||A||₁ = max_j ∑_i |aᵢⱼ|, O(mn) */
double mat_one_norm(int m, int n, const double* A);

/**
 * Condition number estimate κ₁(A) = ||A||₁·||A⁻¹||₁.
 * Uses Hager's algorithm (LAPACK DLANGE + DGECON approach).
 * LU: n×n factors, pivot: permutation. Returns κ₁ or INFINITY.
 *
 * Theorem (Higham 2002): κ₁(A) relates forward error to backward error:
 *   ||Δx||/||x|| ≤ κ₁(A)·||r||/||b||  for Ax=b with residual r=b-Ax̃.
 */
double mat_cond_est(int n, const double* A, const double* LU, const int* pivot);

/* ──── L5: LU with partial pivoting ──── */

/**
 * LU decomposition PA = LU, in-place.
 * After call: A = L\U (L unit lower, U upper), pivot[i] = row swap at step i.
 * Returns 0 on success, -1 if singular.
 *
 * Theorem: Partial pivoting guarantees |lᵢⱼ| ≤ 1 (growth factor ρ_n ≤ 2^{n-1}).
 */
int lu_decomp(int n, double* A, int* pivot);

/** Solve Ax=b using precomputed LU and pivot. Forward+backward substitution O(n²). */
void lu_solve(int n, const double* A, const int* pivot, const double* b, double* x);

/* ──── L5: Cholesky LLᵀ (symmetric positive definite) ──── */

/**
 * Cholesky decomposition A = LLᵀ, in-place lower triangle.
 * Returns 0 on success, -1 if non-positive diagonal.
 *
 * Theorem: A SPD ⇔ ∃! L lower triangular with positive diagonal.
 * Flop count: n³/3 (half of LU).
 */
int cholesky_decomp(int n, double* A);

/** Solve Ax=b using Cholesky factor (lower stored in A). */
void cholesky_solve(int n, const double* A, const double* b, double* x);

/* ──── L5: QR via Householder reflections ──── */

/**
 * QR: A = Q·R.  A (m×n, m≥n), overwritten with R in upper triangle + v below.
 * tau[0..n-1] = Householder reflector scalars.
 * Returns 0 on success.
 *
 * Theorem: For any real m×n matrix, ∃ orthogonal Q and upper-trapezoidal R:
 * A = QR.  min||Ax-b||₂ = ||Qᵀb - Rx||₂ solved by back-substitution on top n rows.
 */
int qr_householder(int m, int n, double* A, double* tau);

/** Least-squares: solve min||Ax-b||₂ via QR. x is n-vector result. */
void qr_least_squares(int m, int n, const double* A, const double* tau,
                      const double* b, double* x);

/* ──── L5: Eigenvalue algorithms ──── */

/**
 * Power iteration: finds dominant eigenvalue (largest |λ|).
 * v (size n, in/out): initial guess → dominant eigenvector.
 * Returns dominant eigenvalue λ₁.
 *
 * Convergence rate: |λ₂/λ₁|^k  (assuming |λ₁|>|λ₂|).
 */
double power_iteration(int n, const double* A, double* v, int max_iter, double tol);

/**
 * Inverse iteration with shift σ: eigenvalue nearest σ.
 * Requires solving (A-σI) at each step via LU.
 *
 * Rayleight quotient: σ_k = vᵀAv / vᵀv accelerates convergence to cubic.
 */
double inverse_iteration(int n, const double* A, double sigma,
                         double* v, int max_iter, double tol);

/**
 * QR algorithm (symmetric, implicit Francis shift) for all eigenvalues.
 * A: n×n symmetric matrix (input), eigenvalues: output vector size n.
 * Uses Wilkinson shift for cubic convergence.
 */
int qr_algorithm_sym(int n, double* A, double* eigenvalues, int max_iter, double tol);

/* ──── L5: Golub-Reinsch SVD ──── */

/**
 * Compute singular value decomposition A = U·Σ·Vᵀ.
 * Returns SVDResult; set compute_vectors=0 for singular values only.
 *
 * Theorem (Eckart-Young): rank-k approximation A_k = U_k·Σ_k·V_kᵀ
 * minimizes ||A-A_k||_F among all rank-k matrices.
 */
SVDResult svd_golub_reinsch(int m, int n, const double* A, int compute_vectors);
void svd_free(SVDResult* r);

/* ──── L3: Sparse matrix-vector (CSR) ──── */

/** y := A·x for CSR matrix, O(nnz). */
void csr_spmv(const CSRMatrix* A, const double* x, double* y);

/** Build CSR from dense matrix, skipping |a| < eps. */
CSRMatrix csr_from_dense(int m, int n, const double* A, double eps);
void csr_free(CSRMatrix* A);

/* ──── Utility ──── */
void mat_print(int m, int n, const double* A, const char* label);

#endif
