#ifndef OMP_ALGORITHMS_H
#define OMP_ALGORITHMS_H

/**
 * omp_algorithms.h — L5 Algorithms: Parallel Compute Kernels
 *
 * L5: Parallel sort, prefix sum (scan), matrix multiply, stencil, histogram
 * L6: Canonical Problems — ParMergeSort, ParScan, ParMMult, ParStencil
 * L7: Applications — Image convolution, N-body gravity, finance Monte Carlo
 *
 * MIT 6.172 / Berkeley CS 267 / CMU 15-418 alignment
 */

#include <stddef.h>
#include <stdint.h>

/* ============================================================
 * L5: Parallel Sorting
 * ============================================================ */

/**
 * Parallel merge sort with OpenMP tasks.
 * Complexity: O(n log n) work, O(n) span (critical path).
 * Cutoff: switch to insertion sort for small partitions.
 * Reference: Cole, R. "Parallel Merge Sort" SIAM J. Computing, 1988.
 */
void omp_parallel_mergesort(int *arr, int n, int cutoff);

/**
 * Parallel quicksort using OpenMP tasking with pivot selection.
 * Uses median-of-three pivot to avoid O(n²) worst case.
 * Complexity: O(n log n) expected, O(n) span.
 */
void omp_parallel_quicksort(int *arr, int n, int cutoff);

/** Verify array is sorted (ascending). Returns 1 if sorted, 0 otherwise. */
int omp_is_sorted(const int *arr, int n);

/* ============================================================
 * L5: Parallel Prefix Sum (Scan)
 * ============================================================ */

/**
 * Exclusive prefix sum (Blelloch scan) — two-pass algorithm.
 * Phase 1 (up-sweep): build partial sums tree in shared array.
 * Phase 2 (down-sweep): propagate prefix from root to leaves.
 * Complexity: O(n) work, O(log n) span.
 * Reference: Blelloch, G. "Prefix Sums and Their Applications"
 *   In Synthesis of Parallel Algorithms, 1990.
 */
void omp_parallel_prefix_sum_exclusive(const int *input, int *output, int n);

/**
 * Inclusive prefix sum. output[i] = sum(input[0]..input[i]).
 * Built on the exclusive scan + final element shift.
 */
void omp_parallel_prefix_sum_inclusive(const int *input, int *output, int n);

/* ============================================================
 * L5: Parallel Matrix Operations
 * ============================================================ */

/**
 * Dense matrix-matrix multiply: C[m][p] = α·A[m][n]·B[n][p] + β·C[m][p].
 * Uses cache-blocking with OpenMP collapse(2) and SIMD inner loop.
 * Block size is auto-tuned to L2 cache size.
 * Complexity: O(m·n·p), optimal cache-oblivious tiling.
 * Reference: Goto, K. and van de Geijn, R. "Anatomy of
 *   high-performance matrix multiplication" ACM TOMS, 2008.
 */
void omp_matrix_multiply(const double *A, const double *B, double *C,
                         int m, int n, int p,
                         double alpha, double beta);

/**
 * Matrix-vector multiply: y = α·A·x + β·y.
 * Hybrid parallel-for + SIMD for inner reduction.
 */
void omp_matrix_vector_multiply(const double *A, const double *x, double *y,
                                int m, int n, double alpha, double beta);

/* ============================================================
 * L5: Parallel Stencil Computation
 * ============================================================ */

/**
 * 2D 5-point Jacobi stencil (heat equation).
 * Performs 'iters' iterations on grid of size w×h.
 * Double-buffered with collapse(2) parallel for.
 * Boundary conditions: Dirichlet (fixed edges).
 * Reference: Strikwerda, J.C. "Finite Difference Schemes and
 *   Partial Differential Equations" SIAM, 2004.
 */
void omp_stencil_jacobi_2d(double *grid, int w, int h, int iters);

/**
 * 2D 9-point stencil (sharper Laplacian).
 * Higher-order approximation for smoother results.
 */
void omp_stencil_9point_2d(double *grid, int w, int h, int iters);

/* ============================================================
 * L5: Parallel Reduction Operations
 * ============================================================ */

/**
 * Parallel dot product of two vectors.
 * Uses tree-based reduction with OpenMP reduction(+:sum).
 * Complexity: O(n/p + log p).
 */
double omp_parallel_dot_product(const double *a, const double *b, int n);

/**
 * Parallel L2 norm (Euclidean norm) of vector.
 * ||x||₂ = sqrt(Σ x[i]²)
 */
double omp_parallel_l2_norm(const double *x, int n);

/**
 * Parallel histogram computation (L7: image processing application).
 * Counts values into 'num_bins' bins. Each bin range = [i*bin_width, (i+1)*bin_width).
 * Uses local histograms + atomic merge to avoid contention.
 */
void omp_parallel_histogram(const double *data, int n,
                             int *bins, int num_bins,
                             double min_val, double max_val);

/* ============================================================
 * L7: Application-Level Kernels
 * ============================================================ */

/**
 * Monte Carlo π estimation using OpenMP parallel random sampling.
 * π ≈ 4 · (points_inside_circle / total_points).
 * Each thread uses independent RNG seed (thread_id) for thread-safety.
 */
double omp_monte_carlo_pi(uint64_t total_samples);

/**
 * N-body gravitational simulation (Barnes-Hut simplified).
 * Direct O(N²) all-pairs force computation, parallelized with for + reduction.
 * Softening factor ε prevents singularity at r=0.
 * Reference: Aarseth, S.J. "Gravitational N-Body Simulations" Cambridge, 2003.
 */
void omp_nbody_direct(const double *px, const double *py, const double *mass,
                       double *ax, double *ay, int n, double epsilon);

#endif /* OMP_ALGORITHMS_H */

/* ============================================================
 * Self-Test
 * ============================================================ */
int omp_algorithms_self_test(void);
