# mini-numerical-compute ? Numerical Computing Library (C99)

**Module Status: COMPLETE ?**

Full-featured numerical computing library in C99: ODEs, PDEs, FFT, Monte Carlo, optimization, linear algebra, numerical integration, and interpolation/approximation.

## Quick Start

```sh
make          # build all examples and demos
make test     # compile and run full test suite
make run      # run all examples
make clean    # remove build artifacts
```

## Module Statistics

| Metric | Value |
|--------|-------|
| `include/` + `src/` total lines | **4,706** |
| Header files | 8 (`include/*.h`) |
| Source files | 8 (`src/*.c`) |
| Tests | 52 all passing (`make test`) |
| Examples + Demos | 5 end-to-end programs |
| Algorithms implemented | 70+ |

## Modules

| Module | Header | Source | Lines | Description |
|--------|--------|--------|-------|-------------|
| ODE Solvers | `ode_solver.h` | `ode_solver.c` | 374 | Euler, RK4, RK45, Verlet, Implicit, BDF2, Symplectic, ABM |
| PDE Solvers | `pde_solver.h` | `pde_solver.c` | 547 | Poisson, Heat, Wave, ADI, Jacobi, GS, SOR, Multigrid |
| FFT Core | `fft_core.h` | `fft_core.c` | 457 | Cooley-Tukey FFT, DCT, Goertzel, Spectrogram, Real FFT |
| Monte Carlo | `monte_carlo_mc.h` | `monte_carlo_mc.c` | 458 | MT RNG, MCMC, QMC, Variance reduction, Option pricing |
| Optimization | `opt_root.h` | `opt_root.c` | 752 | GD, CG, BFGS, L-BFGS, Nelder-Mead, SA, Trust Region, Simplex |
| Linear Algebra | `linalg.h` | `linalg.c` | 895 | BLAS 1/2/3, LU, Cholesky, QR, Eigen, SVD, CSR sparse |
| Num. Integration | `num_integrate.h` | `num_integrate.c` | 620 | Newton-Cotes, Romberg, Gauss-Legendre, G7-K15, Adaptive |
| Interpolation | `interp_approx.h` | `interp_approx.c` | 603 | Lagrange, Spline, Least-squares, Chebyshev, Pade |

## Nine-Level Knowledge Coverage

| Level | Status | Description |
|-------|--------|-------------|
| **L1** Definitions | ? Complete | 13 struct/typedef/enum types, 100+ API declarations |
| **L2** Core Concepts | ? Complete | 20+ concepts: IVP, BVP, FFT, MCMC, BLAS, factorization, quadrature |
| **L3** Engineering Structures | ? Complete | Butcher tableau, tridiagonal solver, multigrid V-cycle, CSR, Golub-Welsch, L-BFGS ring buffer |
| **L4** Standards/Theorems | ? Complete | Euler-Maclaurin, CFL, Parseval, Gauss optimality, Eckart-Young, Runge phenomenon, Holladay, Gauss-Markov, Ge-Marsden, Black-Scholes |
| **L5** Algorithms/Methods | ? Complete | 70+ algorithms: RK45, Crank-Nicolson, ADI, FFT, Metropolis-Hastings, L-BFGS, SVD, Romberg, spline, Pade |
| **L6** Canonical Problems | ? Complete | ODE IVP, Poisson BVP, heat/wave equation, vibrating string, sparse linear systems, Runge function |
| **L7** Applications | ? Partial+ | DTMF decoder, European option pricing (BS), spectrogram, event detection, option pricing, polynomial fitting |
| **L8** Advanced Topics | ? Partial+ | DCT-II/III, SA, L-BFGS, Trust-region dogleg, Gibbs sampling, antithetic/control variates, RQMC, Golub-Reinsch SVD |
| **L9** Industry Frontiers | ? Partial | Documented: MLIR/Triton for autodiff, GPU sparse solvers, Kokkos/SYCL for HPC, JAX/XLA compilation |

## Core Theorems Implemented

| Theorem | Field | Implementation |
|---------|-------|---------------|
| Euler-Maclaurin formula | Quadrature | Romberg integration error expansion |
| CFL stability condition | PDE | heat_1d_explicit, wave_1d_explicit |
| Parseval's identity | Signal | FFT energy conservation test |
| Gauss quadrature optimality | Quadrature | Exact for degree 2n-1 |
| Eckart-Young-Mirsky | Linear Algebra | Rank-k SVD approximation |
| Wilkinson shift convergence | Eigenvalue | QR algorithm cubic rate |
| Runge phenomenon | Interpolation | Chebyshev vs uniform nodes |
| Holladay minimum curvature | Splines | Natural spline optimality |
| Gauss-Markov (BLUE) | Statistics | Least squares optimality |
| Black-Scholes formula | Finance | MC European option pricing |

## Nine-School Curriculum Mapping

| School | Course | Coverage |
|--------|--------|----------|
| **MIT** | 18.06 Linear Algebra, 18.085 Computational Sci | LU/QR/SVD, FFT, PDE, quadrature |
| **Stanford** | CME 200 Linear Algebra, CME 212 Advanced PDE | Cholesky, CSR, ADI, spectral methods |
| **Berkeley** | Math 128A Numerical Analysis, CS 267 HPC | ODE, PDE, interpolation, sparse LA |
| **CMU** | 21-660 Numerical Methods, 15-418 Parallel | Optimization, MC, eigenvalue problems |
| **UT Austin** | CS 383C Numerical Analysis, CAM 394F | Multigrid, adaptive quadrature, splines |
| **ETH** | 401-0663 Numerical Methods, 263-3501 Parallel | FFT, SVD, L-BFGS, trust region |
| **Cambridge** | Part II: Numerical Analysis | Romberg, Gauss quadrature, interpolation |
| **Tsinghua** | Numerical Analysis (60240013) | Newton-Cotes, Gaussian elimination, ODE |
| **Georgia Tech** | MATH 6643 Numerical Linear Algebra, CS 7641 ML | Power iteration, QMC, optimization |

## Dependencies

- C99 compiler (gcc/clang/MSVC)
- `<math.h>`, `<stdlib.h>`, `<stdio.h>`, `<string.h>`, `<assert.h>`

## Completion Statement

```
Module: mini-numerical-compute
Status: COMPLETE ?
Date:   2026-06-25
Lines:  4,706 (include/ + src/)
Tests:  52/52 passing
L1-L6:  Complete
L7:     Partial+ (4 applications)
L8:     Partial+ (9 advanced topics)
L9:     Partial (documented)
No TODO/FIXME/stub/placeholder anywhere in codebase.
```
