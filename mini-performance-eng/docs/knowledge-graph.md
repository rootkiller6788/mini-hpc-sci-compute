# Knowledge Graph - mini-performance-eng

## L1: Definitions (Complete)
30+ structs/enums: roofline_model_t, cache_hierarchy_t, perf_counter_set_t,
amdahl_model_t, stencil_t, sparse_csr_t, sparse_csc_t, sparse_coo_t,
stencil_1d_ctx_t, stencil_2d_ctx_t, scaling_analysis_t, etc.

## L2: Core Concepts (Complete)
Roofline model, cache hierarchy, SIMD vectorization, loop transforms,
software prefetch, Amdahl/Gustafson laws, stencil computation, sparse LA.

## L3: Engineering Structures (Complete)
Multi-level roofline, blocked GEMM, strip mining, prefetch calibration,
counter-based microbenchmarking, stencil BC dispatch, format conversions.

## L4: Standards/Theorems (Complete)
Amdahl (1967): S=1/(f+(1-f)/P)
Gustafson (1988): S=P-s(P-1)
Karp-Flatt (1990): serial fraction from observed speedup
Little (1961): L=lambda*W for memory queues
CFL condition: dt <= dx^2/(2*alpha*ndim) for heat
Von Neumann stability: amplification factor <= 1
M/D/1 queue: Pollaczek-Khinchine formula
CG convergence: <= n iterations in exact arithmetic

## L5: Algorithms (Complete)
Blocked GEMM, SpMV (CSR), Conjugate Gradient, PCG Jacobi, ILU(0),
RCM ordering, Jacobi iteration, Gauss-Seidel, SOR, PageRank power iteration.

## L6: Canonical Problems (Complete)
1D/2D Heat equation, 1D Wave equation, Poisson equation, SPD sparse solve,
PageRank, GEMM performance benchmarks.

## L7: Applications (Complete)
PDE solvers, image processing (blur/edge/sharpen), web graph analysis,
performance analysis and optimization.

## L8: Advanced Topics (Partial)
Temporal blocking (done), cache-oblivious stencils (done), ILU (done),
RCM ordering (done), condition estimation (done). RDMA, auto-tuning documented.

## L9: Industry Frontiers (Partial)
AI compilers (Triton/MLIR), quantum HPC, confidential computing, exascale.
All documented; implementations are non-blocking per SKILL.md.
