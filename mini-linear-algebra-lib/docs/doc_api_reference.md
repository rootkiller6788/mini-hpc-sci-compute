# mini-linear-algebra-lib — API 参考 (API Reference)

## BLAS (`blas_ops.h`)

### Level-1: 向量运算

```c
double blas_dot(int n, const double *x, int incx, const double *y, int incy);
```
> 内积: `result = Σ x[i*incx] * y[i*incy]`

```c
void blas_axpy(int n, double alpha, const double *x, int incx, double *y, int incy);
```
> 向量更新: `y = alpha*x + y`

```c
double blas_nrm2(int n, const double *x, int incx);
```
> Euclidean 范数 (scaled 防止溢出)

```c
void blas_scal(int n, double alpha, double *x, int incx);
```
> 缩放: `x = alpha * x`

```c
void blas_copy(int n, const double *x, int incx, double *y, int incy);
```
> 复制: `y = x`

### Level-2: 矩阵-向量

```c
void blas_gemv(int m, int n, double alpha,
               const double *A, int lda,
               const double *x, int incx,
               double beta, double *y, int incy);
```
> `y = alpha*A*x + beta*y`  (column-major A)

```c
void blas_ger(int m, int n, double alpha,
              const double *x, int incx,
              const double *y, int incy,
              double *A, int lda);
```
> Rank-1 更新: `A = A + alpha*x*y^T`

```c
void blas_trsv(int n, const double *A, int lda,
               double *x, int incx,
               int uplo, int trans, int diag);
```
> 三角求解: `A*x = b`  上行/下行/单位对角

### Level-3: 矩阵-矩阵

```c
void blas_gemm(int m, int n, int k, double alpha,
               const double *A, int lda,
               const double *B, int ldb,
               double beta, double *C, int ldc);
```
> `C = alpha*Aₘₓₖ*Bₖₓₙ + beta*C`  (naive reference)

```c
void blas_trsm(int m, int n, double alpha,
               const double *A, int lda,
               double *B, int ldb,
               int side, int uplo, int trans, int diag);
```
> 三角矩阵求解: `B = alpha * op(A)^(-1) * B`

### Tiled / Packed

```c
void blas_gemm_tiled(int m, int n, int k, double alpha,
                     const double *A, int lda,
                     const double *B, int ldb,
                     double beta, double *C, int ldc,
                     int block_m, int block_n, int block_k);
```
> 缓存分块 GEMM，block_* 默认 64

```c
void blas_pack_block(int rows, int cols,
                     const double *src, int lds,
                     double *dst, int ldd);
```
> 将 A/B 块重新排列为连续存储

```c
void blas_gemm_micro_kernel(int k, double alpha,
                            const double *packed_a,
                            const double *packed_b,
                            double *C, int ldc);
```
> 4×4 register-blocked micro-kernel

---

## LAPACK (`lapack_decomp.h`)

### LU 分解

```c
int lu_getrf(int m, int n, double *A, int lda, int *ipiv);
```
> In-place LU 分解 (部分主元选取)
> 返回 0 成功，>0 奇异

```c
void lu_getrs(int n, int nrhs, const double *A, int lda,
              const int *ipiv, double *B, int ldb, int trans);
```
> 使用 getrf 的结果求解 Ax=B

### QR 分解

```c
void qr_householder(int m, int n, double *A, int lda, double *tau);
```
> Householder QR，tau 存反射系数

```c
void qr_form_q(int m, int n, const double *A, int lda,
               const double *tau, double *Q, int ldq);
```
> 从 householder vectors 恢复 Q

```c
void qr_mult_q(int m, int n, int k, const double *A, int lda,
               const double *tau, double *C, int ldc,
               int side, int trans);
```
> 线性代数库中的 Q 乘法

### Cholesky LL^T

```c
int cholesky_llt(int n, double *A, int lda, int uplo);
```
> In-place Cholesky 分解（下三角），返回 0 成功

```c
void cholesky_solve(int n, int nrhs, const double *A, int lda,
                    double *B, int ldb, int uplo);
```
> 使用 LL^T 分解求解 Ax=B

### SVD

```c
int svd_golub_reinsch(int m, int n, double *A, int lda,
                      double *S, double *U, int ldu,
                      double *VT, int ldvt);
```
> 简化的 Golub-Reinsch SVD（双对角化 + QR 迭代）
> 仅返回奇异值 S

### 特征值

```c
int symm_eigen_qr(int n, double *A, int lda, double *W);
```
> 对称矩阵的 Jacobi 对角化，特征值存于 W

### 条件数

```c
double cond_est_1norm(int n, const double *A, int lda,
                      const int *ipiv, double anorm);
```
> 1-范数条件数估计 (需 LU 分解后的 A 和 ipiv)

---

## Sparse Matrix (`sparse_matrix.h`)

### 数据类型

```c
typedef struct { int nrows, ncols, nnz;
                 int *row_ptr, *col_idx; double *values; } csr_matrix_t;

typedef struct { int nrows, ncols, nnz;
                 int *row, *col; double *val; } coo_matrix_t;

typedef struct { int nrows, ncols, nnz;
                 int *col_ptr, *row_idx; double *values; } csc_matrix_t;

typedef struct { int nrows, ncols, max_nz_per_row;
                 int *col_idx; double *values; } ellpack_matrix_t;
```

### CSR API

```c
void csr_create (csr_matrix_t *mat, int nrows, int ncols, int nnz);
void csr_destroy(csr_matrix_t *mat);
void csr_print  (const csr_matrix_t *mat);
```

### 格式转换

```c
void coo_to_csr(const coo_matrix_t *coo, csr_matrix_t *csr);
void csr_to_coo(const csr_matrix_t *csr, coo_matrix_t *coo);
void csr_to_csc(const csr_matrix_t *csr, csc_matrix_t *csc);
void csr_to_ellpack(const csr_matrix_t *csr, ellpack_matrix_t *ell);
```

### 稀疏运算

```c
void spmv_csr(double alpha, const csr_matrix_t *A,
              const double *x, double beta, double *y);
```
> `y = alpha*A*x + beta*y`

```c
void spgemm_gustavson(const csr_matrix_t *A, const csr_matrix_t *B,
                      csr_matrix_t *C);
```
> Gustavson SpGEMM: `C = A * B`（CSR）

```c
void sparse_trsv_csr(const csr_matrix_t *L, double *x,
                     int uplo, int unit_diag);
```
> 稀疏三角求解 (in-place)

### 重排序与检测

```c
void rcm_ordering (const csr_matrix_t *A, int *perm, int *iperm);
int  is_diagonal  (const csr_matrix_t *A);
int  is_block_tridiag(const csr_matrix_t *A, int block_size);
```

---

## Iterative Solvers (`iterative_solvers.h`)

### 回调类型

```c
typedef void (*matvec_fn_t)(const double *x, double *y, void *ctx);
typedef void (*precond_fn_t)(const double *r, double *z, void *ctx);
```

### 求解器

```c
solve_info_t solver_cg(matvec_fn_t A, precond_fn_t M,
                       const double *b, double *x,
                       int n, int max_iter, double tol, void *ctx);
```
> Conjugate Gradient（SPD 系统）

```c
solve_info_t solver_gmres(matvec_fn_t A, precond_fn_t M,
                          const double *b, double *x,
                          int n, int m, int max_cycles,
                          double tol, void *ctx);
```
> GMRES(m)：重启 Arnoldi，m ≤ n，max_cycles 重启次数

```c
solve_info_t solver_bicgstab(matvec_fn_t A, precond_fn_t M,
                             const double *b, double *x,
                             int n, int max_iter, double tol,
                             void *ctx);
```
> BiCGSTAB（非对称系统）

### 预条件子

```c
void precond_jacobi_setup(const double *diag, int n, void **ctx);
void precond_jacobi_apply(const double *r, double *z, void *ctx);
void precond_jacobi_free(void *ctx);

int  precond_ilu0_setup(const double *A_vals, const int *A_row_ptr,
                        const int *A_col_idx, int n, void **ctx);
void precond_ilu0_apply(const double *r, double *z, void *ctx);
void precond_ilu0_free(void *ctx);

void mg_vcycle_setup(int n_fine, void **ctx);
void mg_vcycle_apply(const double *r, double *z, void *ctx);
void mg_vcycle_free(void *ctx);
```

---

## Eigen Solvers (`eigen_solver.h`)

```c
int power_iteration(int n, const double *A, int lda,
                    double *eigval, double *eigvec,
                    int max_iter, double tol);
```
> 最大特征值 + 对应特征向量

```c
int inverse_iteration(int n, const double *A, int lda,
                      double sigma,
                      double *eigval, double *eigvec,
                      int max_iter, double tol);
```
> 离 sigma 最近的特征值

```c
int qr_algorithm_francis(int n, double *A, int lda,
                         double *eigvals_real, double *eigvals_imag);
```
> Francis 隐式双位移 QR（所有特征值）

```c
int arnoldi_iteration(matvec_fn_t A, int n, int max_k,
                      double *H, int ldh, double *V, int ldv,
                      double *beta, void *ctx);
```
> Krylov 子空间中上 Hessenberg 约化

```c
int lanczos_tridiag(matvec_fn_t A, int n, int max_k,
                    double *alpha, double *beta,
                    double *V, int ldv, void *ctx);
```
> 对称 Lanczos 三对角约化

```c
int golub_kahan_bidiag(matvec_fn_t A, matvec_fn_t AT,
                       int m, int n,
                       double *alpha, double *beta,
                       double *U, int ldu,
                       double *V, int ldv, void *ctx);
```
> Golub-Kahan 双对角化（奇异值前处理）

```c
int spectrum_slicing(matvec_fn_t A, int n,
                     double a, double b,
                     int *k_out, double *eigvals, void *ctx);
```
> 频谱切片 (Sturm 序列计数)
