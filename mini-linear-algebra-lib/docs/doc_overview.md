# mini-linear-algebra-lib — 概览 (Overview)

## 架构设计

```
┌─────────────────────────────────────────────────────┐
│                   User Application                  │
├─────────────────────────────────────────────────────┤
│  Eigen Solver  │  Iterative Solvers  │  Sparse Ops  │
│  (eigen_solver)│ (iterative_solvers) │ (sparse)     │
├─────────────────────────────────────────────────────┤
│              LAPACK (lapack_decomp)                  │
│  LU  │  QR  │  Cholesky  │  SVD  │  Eigen  │  Cond  │
├─────────────────────────────────────────────────────┤
│                   BLAS (blas_ops)                    │
│  Level-1  │  Level-2  │  Level-3  │  Tiled/Packed   │
└─────────────────────────────────────────────────────┘
```

## 模块功能

| 模块 | 头文件 | 源文件 | 功能 |
|------|--------|--------|------|
| **BLAS** | `blas_ops.h` | `blas_ops.c` | 向量/矩阵基本运算，tiled GEMM，micro-kernel |
| **LAPACK** | `lapack_decomp.h` | `lapack_decomp.c` | 矩阵分解 (LU/QR/Cholesky/SVD/Eigen)，条件数 |
| **Sparse** | `sparse_matrix.h` | `sparse_matrix.c` | 稀疏格式 (CSR/COO/CSC/ELLPACK)，SpMV，SpGEMM，RCM |
| **Iterative** | `iterative_solvers.h` | `iterative_solvers.c` | CG，GMRES(m)，BiCGSTAB，Jacobi/ILU/Multigrid |
| **Eigen** | `eigen_solver.h` | `eigen_solver.c` | Power/Inverse/QR/Arnoldi/Lanczos/Golub-Kahan |

## BLAS 三层模型

| Level | 操作 | 复杂度 | 示例 |
|-------|------|--------|------|
| **Level-1** | 向量-向量 | O(n) | `dot`, `axpy`, `nrm2`, `scal`, `copy` |
| **Level-2** | 矩阵-向量 | O(n²) | `gemv`, `ger`, `trsv` |
| **Level-3** | 矩阵-矩阵 | O(n³) | `gemm`, `trsm` |

## LAPACK 分解总结

| 分解 | 函数 | 用途 | 条件 |
|------|------|------|------|
| **LU** | `lu_getrf` / `lu_getrs` | 解 Ax=b | 任意方阵 |
| **QR** | `qr_householder` / `qr_form_q` | 最小二乘，正交化 | 任意矩阵 |
| **Cholesky** | `cholesky_llt` / `cholesky_solve` | SPD 求解 | 对称正定 |
| **SVD** | `svd_golub_reinsch` | 降维，伪逆 | 任意矩阵 |
| **Eigen** | `symm_eigen_qr` | 特征值/向量 | 对称矩阵 |

## 迭代求解器

| 求解器 | 适用矩阵 | 收敛性质 | 存储 |
|--------|----------|----------|------|
| **CG** | SPD | 单调收敛 | 4 向量 |
| **GMRES(m)** | 一般 | 单调 (重启后非单调) | O(mn) + 1 Hessenberg |
| **BiCGSTAB** | 非对称 | 非单调 | 7 向量 |

## 编译与使用

```bash
make          # 构建静态库 libminila.a
make examples # 编译三个示例程序
make demos    # 编译两个演示程序
make clean    # 清理
```

### 链接

```bash
gcc -std=c99 -O3 myapp.c -L. -lminila -lm -o myapp
```

## 性能说明

- **GEMM Tiled**: 带缓存分块和 register-level micro-kernel (4×4)
- **LU**: 部分主元选取
- **Cholesky**: 下三角 in-place
- **Sparse**: CSR 格式为主要存储，SpMV 行优先并行友好
- **CG/GMRES/BiCGSTAB**: 支持回调式 matvec 和预条件子
