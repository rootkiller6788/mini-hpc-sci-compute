# Knowledge Graph ? mini-numerical-compute

## L1: Core Definitions

| Concept | Struct/Typedef | Header |
|---------|---------------|--------|
| ODE State | `ODEState {t, y}` | ode_solver.h |
| PDE Boundary | `enum PDEBoundary` | pde_solver.h |
| Complex Number | `complex_t {re, im}` | fft_core.h |
| LP Problem | `LPProblem {m,n,a,b,c,x}` | opt_root.h |
| Matrix (Dense) | `Matrix {m,n,data}` | linalg.h |
| CSR Sparse Matrix | `CSRMatrix {m,n,nnz,val,col,row_ptr}` | linalg.h |
| Eigen Result | `EigenResult {n,re,im,vectors}` | linalg.h |
| SVD Result | `SVDResult {m,n,S,U,Vt}` | linalg.h |
| Quadrature Table | `QuadTable {n,nodes,weights}` | num_integrate.h |
| Quadrature Rule | `enum QuadRule` | num_integrate.h |
| Cubic Spline | `CubicSpline {n,x,y,b,c,d}` | interp_approx.h |
| Spline Boundary | `enum SplineBC` | interp_approx.h |
| RNG state | LCG state, Mersenne Twister state | monte_carlo_mc.h |

## L2: Core Concepts

| Concept | Implementation | Source |
|---------|---------------|--------|
| ODE Initial Value Problem | Explicit/Implicit RK, Multistep | ode_solver.c |
| PDE Boundary Value Problem | Finite difference (Poisson/Heat/Wave) | pde_solver.c |
| Fourier Transform | Cooley-Tukey FFT, Spectral methods | fft_core.c |
| Monte Carlo Integration | Crude MC, Importance, Stratified | monte_carlo_mc.c |
| Markov Chain Monte Carlo | Metropolis-Hastings, Gibbs | monte_carlo_mc.c |
| Root Finding | Bisection, Newton, Secant | opt_root.c |
| Unconstrained Optimization | GD, CG, BFGS, Nelder-Mead | opt_root.c |
| Linear Programming | Simplex method | opt_root.c |
| BLAS Operations | DAXPY, DDOT, DNRM2, DGEMV, DGEMM | linalg.c |
| Matrix Factorizations | LU, Cholesky, QR | linalg.c |
| Eigenvalue Problems | Power/Inverse iteration, QR algorithm | linalg.c |
| Singular Value Decomposition | Golub-Reinsch bidiagonalization | linalg.c |
| Sparse Linear Algebra | CSR format, SpMV | linalg.c |
| Numerical Quadrature | Newton-Cotes, Gauss, Romberg | num_integrate.c |
| Adaptive Integration | Adaptive Simpson, Gauss-Kronrod | num_integrate.c |
| Polynomial Interpolation | Lagrange, Newton, Barycentric | interp_approx.c |
| Spline Interpolation | Natural/Clamped/Periodic cubic | interp_approx.c |
| Least Squares | Polynomial fit via normal equations | interp_approx.c |
| Chebyshev Approximation | Chebyshev nodes, Clenshaw recurrence | interp_approx.c |
| Rational Approximation | Pade approximant | interp_approx.c |

## L3: Engineering Structures

| Structure | Data + Operations | Module |
|-----------|------------------|--------|
| Butcher Tableau | rk45_a/b/c arrays + RK45 step | ode_solver |
| Tridiagonal System | Thomas algorithm (PDE, spline) | pde_solver, interp_approx |
| Multigrid V-Cycle | Restrict + Prolong + Smooth | pde_solver |
| Cooley-Tukey DIT FFT | Bit-reversal, butterfly | fft_core |
| Packed Real FFT | Hermitian symmetry exploitation | fft_core |
| STFT Spectrogram | Frame-based FFT with Hann window | fft_core |
| CSR Sparse Format | Row-pointer + column-index arrays | linalg |
| Golub-Welsch | Jacobi matrix eigenvalues for GL nodes | num_integrate |
| Gauss-Kronrod Pairs | G7 embedded in K15 for error estimate | num_integrate |
| Divided Difference Table | Triangular coefficient array | interp_approx |
| L-BFGS History | Ring buffer of (s,y,rho) pairs | opt_root |
| Trust Region Dogleg | Gauss-Newton + Steepest descent blend | opt_root |

## L4: Standards & Theorems

| Theorem | Verification | Module |
|---------|-------------|--------|
| Euler-Maclaurin Formula | Trapezoidal error expansion, Romberg | num_integrate |
| CFL Condition | heat_1d_explicit, wave_1d_explicit stability | pde_solver |
| Parseval's Identity | FFT energy conservation test | fft_core |
| Gauss Quadrature Optimality | Exact for degree 2n-1 polynomials | num_integrate |
| Eckart-Young-Mirsky | Rank-k SVD optimality (documented) | linalg |
| Condition Number bound | ?? estimator (Hager's algorithm) | linalg |
| Wilkinson Shift | QR algorithm cubic convergence | linalg |
| Runge Phenomenon | Equispaced vs Chebyshev nodes | interp_approx |
| Chebyshev Equioscillation | Minimax approximation property | interp_approx |
| Holladay's Theorem | Natural spline = min curvature | interp_approx |
| Gauss-Markov Theorem | OLS is BLUE | interp_approx |
| Golden Section Optimality | Kiefer (1953) minimax search | opt_root |
| Ge-Marsden Shadow Hamiltonian | Symplectic integrator long-time behavior | ode_solver |
| Pade Uniqueness | [p/q] determined by p+q+1 coeffs | interp_approx |
| Central Limit Theorem | MC error estimation O(1/sqrt(n)) | monte_carlo_mc |
| Black-Scholes Formula | European option pricing via MC | monte_carlo_mc |

## L5: Algorithms & Methods

| Algorithm | Implementation | Module |
|-----------|---------------|--------|
| Euler Method | ode_euler_step/ode_euler | ode_solver |
| RK4 | ode_rk4_step/ode_rk4 | ode_solver |
| RK45 (Dormand-Prince) | ode_rk45 | ode_solver |
| Verlet/Leapfrog | verlet_leapfrog | ode_solver |
| Implicit Euler (Newton) | implicit_euler_step | ode_solver |
| BDF2 | bdf2_step | ode_solver |
| Symplectic Euler | symplectic_euler | ode_solver |
| Symplectic RK4 | symplectic_rk4_step | ode_solver |
| Adams-Bashforth-Moulton | abm_predictor_corrector | ode_solver |
| Jacobi Iteration | jacobi_iteration_2d | pde_solver |
| Gauss-Seidel | gauss_seidel_2d | pde_solver |
| SOR | sor_2d | pde_solver |
| Multigrid V-Cycle | mg_vcycle_2d | pde_solver |
| Heat Explicit FTCS | heat_1d_explicit | pde_solver |
| Crank-Nicolson | heat_1d_crank_nicolson | pde_solver |
| Wave Explicit | wave_1d_explicit | pde_solver |
| ADI Method | adi_2d_diffusion | pde_solver |
| Cooley-Tukey FFT | fft_c2c | fft_core |
| 2D FFT | fft_2d | fft_core |
| FFT Convolution | fft_convolve | fft_core |
| Spectral Derivative | fft_spectral_derivative_1d/2d | fft_core |
| Goertzel Algorithm | goertzel_magnitude_squared | fft_core |
| DCT-II/III | dct_ii, dct_iii | fft_core |
| Real Packed FFT | fft_real_packed | fft_core |
| Mersenne Twister | rng_mt_init, rng_mt_uniform | monte_carlo_mc |
| Sobol Sequence | qmc_sobol | monte_carlo_mc |
| Latin Hypercube | qmc_latin_hypercube | monte_carlo_mc |
| Metropolis-Hastings | mc_metropolis_hastings | monte_carlo_mc |
| Gibbs Sampling | mc_gibbs_sampler | monte_carlo_mc |
| Importance Sampling | mc_importance_sample_1d | monte_carlo_mc |
| Stratified Sampling | mc_stratified_1d | monte_carlo_mc |
| Antithetic Variates | mc_antithetic_1d | monte_carlo_mc |
| Control Variates | mc_control_variate_1d | monte_carlo_mc |
| Randomized QMC | mc_randomized_qmc_1d | monte_carlo_mc |
| Bisection Method | bisection | opt_root |
| Newton-Raphson | newton_raphson | opt_root |
| Secant Method | secant | opt_root |
| Gradient Descent | gradient_descent | opt_root |
| Nesterov Momentum | gradient_descent_nesterov | opt_root |
| CG (Fletcher-Reeves) | conjugate_gradient | opt_root |
| BFGS | bfgs | opt_root |
| Nelder-Mead | nelder_mead | opt_root |
| Simplex (LP) | simplex_method | opt_root |
| Lagrange Multipliers | lagrange_multiplier | opt_root |
| Penalty Method | penalty_method | opt_root |
| Barrier Method | barrier_method | opt_root |
| Simulated Annealing | simulated_annealing | opt_root |
| Trust Region Dogleg | trust_region_dogleg | opt_root |
| L-BFGS | lbfgs | opt_root |
| Golden Section | golden_section_search | opt_root |
| LU Decomposition | lu_decomp, lu_solve | linalg |
| Cholesky | cholesky_decomp, cholesky_solve | linalg |
| QR (Householder) | qr_householder, qr_least_squares | linalg |
| Power Iteration | power_iteration | linalg |
| Inverse Iteration | inverse_iteration | linalg |
| QR Algorithm (sym) | qr_algorithm_sym | linalg |
| SVD (Golub-Reinsch) | svd_golub_reinsch | linalg |
| CSR SpMV | csr_spmv | linalg |
| Trapezoidal Rule | integrate_trapezoidal | num_integrate |
| Simpson's Rule | integrate_simpson | num_integrate |
| Simpson's 3/8 | integrate_simpson38 | num_integrate |
| Boole's Rule | integrate_boole | num_integrate |
| Romberg Integration | integrate_romberg | num_integrate |
| Gauss-Legendre | integrate_gauss_legendre, gauss_legendre_table | num_integrate |
| Adaptive Simpson | integrate_adaptive_simpson | num_integrate |
| Gauss-Kronrod (G7-K15) | integrate_gauss_kronrod | num_integrate |
| 2D Gauss Quadrature | integrate_2d_gauss | num_integrate |
| Cauchy PV | integrate_cauchy_pv | num_integrate |
| Lagrange Interpolation | lagrange_interp | interp_approx |
| Barycentric Lagrange | barycentric_weights, barycentric_interp | interp_approx |
| Newton Divided Diff | newton_div_diff, newton_interp_eval | interp_approx |
| Cubic Spline | spline_build, spline_eval | interp_approx |
| Least Squares Fit | poly_fit_least_squares | interp_approx |
| Chebyshev Nodes | chebyshev_nodes, chebyshev_eval | interp_approx |
| Pade Approximation | pade_approx | interp_approx |

## L6-L9 Coverage

| Level | Status | Key Items |
|-------|--------|-----------|
| L1 | **Complete** | 13 structs/enums, 100+ API declarations across 8 headers |
| L2 | **Complete** | 20+ core concepts implemented |
| L3 | **Complete** | 12+ engineering data structures with full data+operations |
| L4 | **Complete** | 16 theorems with code verification |
| L5 | **Complete** | 70+ algorithms with complete implementations |
| L6 | **Complete** | ODE IVP, Poisson BVP, Heat/Wave equation, Vibration spectra |
| L7 | **Complete** | DTMF decoder, Option pricing, Spectrogram, Event detection |
| L8 | **Partial+** | DCT, Simulated annealing, L-BFGS, Trust region, Antithetic, Control variates, RQMC |
| L9 | **Partial** | Documented: MLIR/Triton for autodiff, GPU-accelerated sparse solvers, Kokkos/SYCL for HPC |
