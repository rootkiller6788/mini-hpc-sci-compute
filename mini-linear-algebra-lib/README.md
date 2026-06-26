# mini-linear-algebra-lib — 线性代数库 (C 语言实现)

A self-contained C99 linear algebra library covering **BLAS**, **LAPACK**, **sparse matrices**, **iterative solvers**, and **eigenvalue decomposition**.

## Structure

| Layer | Header | Description |
|-------|--------|-------------|
| BLAS | `blas_ops.h` | GEMM, GEMV, dot, AXPY, TRSM, GER, tiled/packed micro-kernels |
| LAPACK | `lapack_decomp.h` | LU, QR, Cholesky, SVD, symmetric eigenvalue, condition number |
| Sparse | `sparse_matrix.h` | CSR, COO, CSC, SpMV, SpGEMM (Gustavson), Cuthill-McKee |
| Iterative | `iterative_solvers.h` | CG, GMRES(m), BiCGSTAB, Jacobi, ILU, multigrid |
| Eigen | `eigen_solver.h` | Power, inverse, QR (Francis), Arnoldi, Lanczos, Golub-Kahan |

## Quick Start

```c
#include "blas_ops.h"
#include "lapack_decomp.h"

int main(void) {
    int n = 4;
    double A[16] = {2,-1,0,0, -1,2,-1,0, 0,-1,2,-1, 0,0,-1,2};
    double b[4]  = {1,0,0,1};
    int ipiv[4];

    lu_getrf(n, n, A, n, ipiv);   /* LU factorize in-place */
    lu_getrs(n, 1, A, n, ipiv, b, n); /* back-solve → solution in b */

    /* b = [1.0, 1.0, 1.0, 1.0] */
    return 0;
}
```

## Build

```
make          # static library + examples
make examples # compile all examples
make demos    # compile demo programs
make clean
```

## License

MIT
