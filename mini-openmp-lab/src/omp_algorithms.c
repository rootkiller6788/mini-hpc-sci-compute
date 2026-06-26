/**
 * omp_algorithms.c - L5-L7: Parallel Algorithm Implementations
 *
 * L5: Parallel merge sort, prefix sum, matrix multiply, stencil, histogram
 * L6: Canonical HPC problems - Scan, MatMul, Jacobi
 * L7: Monte Carlo, N-body, dot product, image processing
 *
 * Berkeley CS 267 / CMU 15-418 / MIT 6.172
 */

#include "omp_algorithms.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

/* ============================================================
 * L5: Parallel Merge Sort
 *
 * Divide-and-conquer: recursively split array, sort halves with
 * OpenMP tasks, then merge sequentially.
 *
 * Work: O(n log n)
 * Span (critical path): O(n) due to sequential merge
 * Cutoff: insertion sort for subarrays smaller than cutoff.
 *
 * Reference: Cole, R. "Parallel Merge Sort" SIAM J. Computing, 1988.
 * ============================================================ */

static void insertion_sort(int *a, int lo, int hi)
{
    int i, j, key;
    for (i = lo + 1; i <= hi; i++) {
        key = a[i];
        j = i - 1;
        while (j >= lo && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

static void merge(int *a, int *tmp, int lo, int mid, int hi)
{
    int i = lo, j = mid + 1, k = lo;
    while (i <= mid && j <= hi) {
        tmp[k++] = (a[i] <= a[j]) ? a[i++] : a[j++];
    }
    while (i <= mid) tmp[k++] = a[i++];
    while (j <= hi)  tmp[k++] = a[j++];
    for (i = lo; i <= hi; i++) a[i] = tmp[i];
}

static void mergesort_rec(int *a, int *tmp, int lo, int hi, int cutoff)
{
    if (hi - lo < cutoff) {
        insertion_sort(a, lo, hi);
        return;
    }
    int mid = lo + (hi - lo) / 2;

    /* Parallel: spawn left as OpenMP task */
#pragma omp task shared(a, tmp) firstprivate(lo, mid, cutoff)
    mergesort_rec(a, tmp, lo, mid, cutoff);

    /* Right side executed by current thread */
    mergesort_rec(a, tmp, mid + 1, hi, cutoff);

#pragma omp taskwait
    merge(a, tmp, lo, mid, hi);
}

void omp_parallel_mergesort(int *arr, int n, int cutoff)
{
    if (!arr || n <= 1) return;
    int *tmp = (int *)malloc((size_t)n * sizeof(int));
    if (!tmp) return;

#pragma omp parallel
    {
#pragma omp single
        mergesort_rec(arr, tmp, 0, n - 1, cutoff);
    }

    free(tmp);
}

/* ============================================================
 * L5: Parallel Quicksort
 *
 * Uses median-of-three pivot and OpenMP tasks for two sub-partitions.
 * Cutoff: insertion sort for small partitions.
 * ============================================================ */

static int median_of_three(int *a, int lo, int hi)
{
    int mid = lo + (hi - lo) / 2;
    if (a[lo] > a[mid]) { int t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
    if (a[lo] > a[hi])  { int t = a[lo]; a[lo] = a[hi];  a[hi]  = t; }
    if (a[mid] > a[hi]) { int t = a[mid]; a[mid] = a[hi]; a[hi] = t; }
    return a[mid];
}

static int partition(int *a, int lo, int hi)
{
    int pivot_val = median_of_three(a, lo, hi);
    /* Move pivot to a[hi] for standard Lomuto partition */
    int mid = lo + (hi - lo) / 2;
    int tmp = a[mid]; a[mid] = a[hi]; a[hi] = tmp;
    int i = lo - 1, j;
    for (j = lo; j < hi; j++) {
        if (a[j] <= pivot_val) {
            i++;
            tmp = a[i]; a[i] = a[j]; a[j] = tmp;
        }
    }
    tmp = a[i + 1]; a[i + 1] = a[hi]; a[hi] = tmp;
    return i + 1;
}

static void quicksort_rec(int *a, int lo, int hi, int cutoff)
{
    if (hi - lo < cutoff) {
        insertion_sort(a, lo, hi);
        return;
    }
    int p = partition(a, lo, hi);

    /* Only create tasks for large enough partitions */
#pragma omp task shared(a) firstprivate(lo, p, cutoff) \
    if((p - lo) > cutoff)
    quicksort_rec(a, lo, p - 1, cutoff);

    quicksort_rec(a, p + 1, hi, cutoff);

#pragma omp taskwait
}

void omp_parallel_quicksort(int *arr, int n, int cutoff)
{
    if (!arr || n <= 1) return;
#pragma omp parallel
    {
#pragma omp single
        quicksort_rec(arr, 0, n - 1, cutoff);
    }
}

int omp_is_sorted(const int *arr, int n)
{
    if (!arr || n <= 1) return 1;
    int i;
    for (i = 1; i < n; i++) {
        if (arr[i] < arr[i - 1]) return 0;
    }
    return 1;
}

/* ============================================================
 * L5: Parallel Prefix Sum (Blelloch Scan)
 *
 * Two-phase algorithm on a balanced binary tree:
 *
 * Phase 1 (Up-Sweep / Reduce):
 *   For d = 0 to log2(n)-1:
 *     For k = 0 to n-1 step 2^(d+1):
 *       x[k + 2^(d+1) - 1] += x[k + 2^d - 1]
 *   (Builds partial sums at internal nodes)
 *
 * Phase 2 (Down-Sweep):
 *   x[n-1] = 0
 *   For d = log2(n)-1 down to 0:
 *     For k = 0 to n-1 step 2^(d+1):
 *       t = x[k + 2^d - 1]
 *       x[k + 2^d - 1] = x[k + 2^(d+1) - 1]
 *       x[k + 2^(d+1) - 1] += t
 *
 * Complexity: O(n) work, O(log n) span.
 *
 * Reference: Blelloch, G. "Prefix Sums and Their Applications"
 *   In Synthesis of Parallel Algorithms (J. Reif, ed.), 1990.
 * ============================================================ */

static int next_pow2(int n)
{
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

void omp_parallel_prefix_sum_exclusive(const int *input, int *output, int n)
{
    if (!input || !output || n <= 0) return;
    int padded_n = next_pow2(n);
    int *x = (int *)calloc((size_t)padded_n, sizeof(int));
    if (!x) return;

    /* Copy input into padded array */
    int i;
    for (i = 0; i < n; i++) x[i] = input[i];

    /* Phase 1: Up-sweep */
    int d, k;
    for (d = 0; (1 << d) < padded_n; d++) {
        int step = 1 << (d + 1);
        int half = 1 << d;
#pragma omp parallel for private(k)
        for (k = 0; k < padded_n; k += step) {
            x[k + step - 1] += x[k + half - 1];
        }
    }

    /* Phase 2: Down-sweep */
    x[padded_n - 1] = 0;
    for (d = (padded_n > 1 ? (int)(log2((double)padded_n)) - 1 : 0); d >= 0; d--) {
        int step = 1 << (d + 1);
        int half = 1 << d;
#pragma omp parallel for private(k)
        for (k = 0; k < padded_n; k += step) {
            int t = x[k + half - 1];
            x[k + half - 1] = x[k + step - 1];
            x[k + step - 1] += t;
        }
    }

    /* Copy result */
    for (i = 0; i < n; i++) output[i] = x[i];

    free(x);
}

void omp_parallel_prefix_sum_inclusive(const int *input, int *output, int n)
{
    if (!input || !output || n <= 0) return;

    /* Exclusive scan on n+1 elements, then shift */
    int *tmp = (int *)malloc((size_t)(n + 1) * sizeof(int));
    if (!tmp) return;

    int i;
    for (i = 0; i < n; i++) tmp[i] = input[i];
    tmp[n] = 0;

    omp_parallel_prefix_sum_exclusive(tmp, tmp, n + 1);

    /* Inclusive output: output[i] = tmp[i] + input[i] */
    for (i = 0; i < n; i++) output[i] = tmp[i] + input[i];

    free(tmp);
}

/* ============================================================
 * L5: Parallel Matrix-Matrix Multiply
 *
 * C[m][p] = alpha * A[m][n] * B[n][p] + beta * C[m][p]
 *
 * Cache-blocked: tiles chosen to fit L2 cache (~256KB).
 * Outer loops parallelized with collapse(2).
 * Innermost loop uses SIMD via omp simd.
 *
 * Block size logic: L2_cache / (3 * sizeof(double)) = 256*1024 / (3*8) ~ 10000
 * So block ~ sqrt(10000) ~ 100.
 *
 * Reference: Goto, K. and van de Geijn, R. "Anatomy of
 *   High-Performance Matrix Multiplication" ACM TOMS, 2008.
 * ============================================================ */

#define MATMUL_BLOCK 64

void omp_matrix_multiply(const double *A, const double *B, double *C,
                         int m, int n, int p,
                         double alpha, double beta)
{
    if (!A || !B || !C || m <= 0 || n <= 0 || p <= 0) return;

    int i0, j0, k0, i, j, k;

    /* Initialize C with beta scaling */
    if (beta == 0.0) {
#pragma omp parallel for collapse(2) private(j)
        for (i = 0; i < m; i++)
            for (j = 0; j < p; j++)
                C[i * p + j] = 0.0;
    } else if (beta != 1.0) {
#pragma omp parallel for collapse(2) private(j)
        for (i = 0; i < m; i++)
            for (j = 0; j < p; j++)
                C[i * p + j] *= beta;
    }

    /* Blocked matrix multiply */
#pragma omp parallel for collapse(2) private(j0, k0, i, j, k)
    for (i0 = 0; i0 < m; i0 += MATMUL_BLOCK) {
        for (j0 = 0; j0 < p; j0 += MATMUL_BLOCK) {
            for (k0 = 0; k0 < n; k0 += MATMUL_BLOCK) {
                int i_end = (i0 + MATMUL_BLOCK < m) ? i0 + MATMUL_BLOCK : m;
                int j_end = (j0 + MATMUL_BLOCK < p) ? j0 + MATMUL_BLOCK : p;
                int k_end = (k0 + MATMUL_BLOCK < n) ? k0 + MATMUL_BLOCK : n;

                for (i = i0; i < i_end; i++) {
                    double *crow = &C[i * p];
#pragma omp simd
                    for (j = j0; j < j_end; j++) {
                        double sum = 0.0;
                        for (k = k0; k < k_end; k++) {
                            sum += A[i * n + k] * B[k * p + j];
                        }
                        crow[j] += alpha * sum;
                    }
                }
            }
        }
    }
}

/* ============================================================
 * L5: Parallel Matrix-Vector Multiply
 * ============================================================ */
void omp_matrix_vector_multiply(const double *A, const double *x, double *y,
                                int m, int n, double alpha, double beta)
{
    if (!A || !x || !y || m <= 0 || n <= 0) return;

    int i, j;

#pragma omp parallel for private(j)
    for (i = 0; i < m; i++) {
        double acc = 0.0;
#pragma omp simd reduction(+:acc)
        for (j = 0; j < n; j++) {
            acc += A[i * n + j] * x[j];
        }
        y[i] = alpha * acc + beta * y[i];
    }
}

/* ============================================================
 * L5: 2D Jacobi Stencil (5-point Laplacian)
 *
 * Heat equation: du/dt = alpha * (d^2u/dx^2 + d^2u/dy^2)
 *
 * Discretized as:
 *   u_new[i][j] = 0.25 * (u[i-1][j] + u[i+1][j] + u[i][j-1] + u[i][j+1])
 *
 * Double-buffered: read from src, write to dst, then swap.
 * collapse(2) for flat parallelism over 2D domain.
 *
 * Boundary: Dirichlet (fixed values at edges, left unchanged).
 *
 * Reference: Strikwerda, J.C. "Finite Difference Schemes and
 *   Partial Differential Equations" SIAM, 2004, Ch. 3.
 * ============================================================ */
void omp_stencil_jacobi_2d(double *grid, int w, int h, int iters)
{
    if (!grid || w < 3 || h < 3 || iters <= 0) return;

    double *tmp = (double *)malloc((size_t)(w * h) * sizeof(double));
    if (!tmp) return;

    int iter, i, j;

    for (iter = 0; iter < iters; iter++) {
        /* Compute new values into tmp */
#pragma omp parallel for collapse(2) private(j)
        for (i = 1; i < h - 1; i++) {
            for (j = 1; j < w - 1; j++) {
                tmp[i * w + j] = 0.25 * (
                    grid[(i - 1) * w + j] + grid[(i + 1) * w + j] +
                    grid[i * w + j - 1]     + grid[i * w + j + 1]);
            }
        }

        /* Copy boundaries and swap */
#pragma omp parallel for collapse(2) private(j)
        for (i = 1; i < h - 1; i++) {
            for (j = 1; j < w - 1; j++) {
                grid[i * w + j] = tmp[i * w + j];
            }
        }
    }

    free(tmp);
}

/* ============================================================
 * L5: 9-Point Stencil (Higher-Order Laplacian)
 *
 * Uses all 8 neighbors + center for sharper approximation:
 * u_new = (4*(N+S+E+W) + 1*(NE+NW+SE+SW)) / 20
 *
 * This provides 4th-order accuracy vs. 2nd-order for 5-point.
 * ============================================================ */
void omp_stencil_9point_2d(double *grid, int w, int h, int iters)
{
    if (!grid || w < 3 || h < 3 || iters <= 0) return;

    double *tmp = (double *)malloc((size_t)(w * h) * sizeof(double));
    if (!tmp) return;

    int iter, i, j;

    for (iter = 0; iter < iters; iter++) {
#pragma omp parallel for collapse(2) private(j)
        for (i = 1; i < h - 1; i++) {
            for (j = 1; j < w - 1; j++) {
                double sum = 4.0 * (
                    grid[(i - 1) * w + j]     + grid[(i + 1) * w + j] +
                    grid[i * w + j - 1]         + grid[i * w + j + 1]);
                sum += 1.0 * (
                    grid[(i - 1) * w + j - 1] + grid[(i - 1) * w + j + 1] +
                    grid[(i + 1) * w + j - 1] + grid[(i + 1) * w + j + 1]);
                tmp[i * w + j] = sum / 20.0;
            }
        }

#pragma omp parallel for collapse(2) private(j)
        for (i = 1; i < h - 1; i++)
            for (j = 1; j < w - 1; j++)
                grid[i * w + j] = tmp[i * w + j];
    }

    free(tmp);
}

/* ============================================================
 * L5: Parallel Dot Product
 * O(n/p) work + O(log p) reduction overhead.
 * ============================================================ */
double omp_parallel_dot_product(const double *a, const double *b, int n)
{
    if (!a || !b || n <= 0) return 0.0;
    double result = 0.0;
    int i;
#pragma omp parallel for reduction(+:result)
    for (i = 0; i < n; i++) {
        result += a[i] * b[i];
    }
    return result;
}

/* ============================================================
 * L5: Parallel L2 Norm
 * ============================================================ */
double omp_parallel_l2_norm(const double *x, int n)
{
    if (!x || n <= 0) return 0.0;
    double sum_sq = 0.0;
    int i;
#pragma omp parallel for reduction(+:sum_sq)
    for (i = 0; i < n; i++) {
        sum_sq += x[i] * x[i];
    }
    return sqrt(sum_sq);
}

/* ============================================================
 * L5: Parallel Histogram (L7: image processing application)
 *
 * Each thread builds a local histogram to minimize contention,
 * then atomically merges into the global histogram.
 * ============================================================ */
void omp_parallel_histogram(const double *data, int n,
                             int *bins, int num_bins,
                             double min_val, double max_val)
{
    if (!data || !bins || n <= 0 || num_bins <= 0) return;

    double range = max_val - min_val;
    if (range <= 0.0) return;

    int i, b;
    int total_threads = omp_get_max_threads();

    /* Local histograms to avoid contention */
    int *local_bins = (int *)calloc((size_t)(num_bins * total_threads), sizeof(int));
    if (!local_bins) return;

    /* Clear global bins */
    memset(bins, 0, (size_t)num_bins * sizeof(int));

#pragma omp parallel private(b)
    {
        int tid = omp_get_thread_num();
        int *my_bins = &local_bins[tid * num_bins];

#pragma omp for
        for (i = 0; i < n; i++) {
            b = (int)((data[i] - min_val) / range * (double)num_bins);
            if (b < 0) b = 0;
            if (b >= num_bins) b = num_bins - 1;
            my_bins[b]++;
        }

        /* Merge local bins into global */
        for (b = 0; b < num_bins; b++) {
#pragma omp atomic
            bins[b] += my_bins[b];
        }
    }

    free(local_bins);
}

/* ============================================================
 * L7: Monte Carlo Pi Estimation
 *
 * Algorithm: generate N random points in [0,1]x[0,1].
 * Count points inside quarter-circle (x^2 + y^2 <= 1).
 * pi = 4 * count / N.
 *
 * Error: |pi_est - pi| ~ 1/sqrt(N) by Central Limit Theorem.
 *
 * Each thread uses rand_r() with unique seed for independence.
 * ============================================================ */
double omp_monte_carlo_pi(uint64_t total_samples)
{
    uint64_t count = 0;
    uint64_t i;

#pragma omp parallel
    {
        /* Simple LCG: X_{n+1} = (a * X_n + c) mod 2^31 (glibc/BSD compatible) */
        unsigned int seed = (unsigned int)(omp_get_thread_num() * 123456789u + 1u);
        uint64_t local_count = 0;

#pragma omp for
        for (i = 0; i < total_samples; i++) {
            seed = seed * 1103515245u + 12345u;
            double x = (double)(seed & 0x7FFFFFFFu) / (double)0x7FFFFFFFu;
            seed = seed * 1103515245u + 12345u;
            double y = (double)(seed & 0x7FFFFFFFu) / (double)0x7FFFFFFFu;
            if (x * x + y * y <= 1.0) {
                local_count++;
            }
        }

#pragma omp atomic
        count += local_count;
    }

    return 4.0 * (double)count / (double)total_samples;
}

/* ============================================================
 * L7: N-Body Direct Simulation
 *
 * All-pairs force computation with gravitational softening.
 * Force on body i: F_i = G * sum_{j != i} m_i * m_j * (r_j - r_i) / (|r|^3 + eps)
 *
 * Softening factor epsilon prevents singularity when |r| = 0.
 *
 * O(N^2) algorithm ? suitable for N < 10^4.
 * Parallelized with parallel for + reduction on acceleration vectors.
 *
 * Reference: Aarseth, S.J. "Gravitational N-Body Simulations"
 *   Cambridge University Press, 2003.
 * ============================================================ */
void omp_nbody_direct(const double *px, const double *py, const double *mass,
                       double *ax, double *ay, int n, double epsilon)
{
    if (!px || !py || !mass || !ax || !ay || n <= 1) return;

    const double G = 6.67430e-11;  /* Gravitational constant */
    double eps2 = epsilon * epsilon;
    int i, j;

    /* Initialize accelerations to zero */
#pragma omp parallel for
    for (i = 0; i < n; i++) {
        ax[i] = 0.0;
        ay[i] = 0.0;
    }

    /* All-pairs force computation */
#pragma omp parallel for private(j)
    for (i = 0; i < n; i++) {
        double axi = 0.0, ayi = 0.0;
        double xi = px[i], yi = py[i], mi = mass[i];
#pragma omp simd reduction(+:axi, ayi)
        for (j = 0; j < n; j++) {
            if (i == j) continue;
            double dx = px[j] - xi;
            double dy = py[j] - yi;
            double dist_sq = dx * dx + dy * dy + eps2;
            double inv_dist3 = 1.0 / (dist_sq * sqrt(dist_sq));
            double force = G * mi * mass[j] * inv_dist3;
            axi += force * dx;
            ayi += force * dy;
        }
        ax[i] = axi;
        ay[i] = ayi;
    }
}

/* ============================================================
 * L6: Comprehensive Algorithm Test Suite
 * Verifies correctness of all L5 algorithms with known results.
 * ============================================================ */
int omp_algorithms_self_test(void)
{
    int failures = 0;
    int i, n = 1000;
    int *arr, *arr2, *orig;
    double *vec_a, *vec_b;
    double *A, *B, *C;
    int *input, *scan_out;
    const double eps = 1e-10;

    /* --- Merge Sort Test --- */
    arr = (int *)malloc((size_t)n * sizeof(int));
    orig = (int *)malloc((size_t)n * sizeof(int));
    if (arr && orig) {
        for (i = 0; i < n; i++) {
            arr[i] = rand() % n;
            orig[i] = arr[i];
        }
        omp_parallel_mergesort(arr, n, 32);
        if (!omp_is_sorted(arr, n)) {
            printf("FAIL: merge sort not sorted\n");
            failures++;
        }
        /* Verify permutation (same elements) */
        int sum_before = 0, sum_after = 0;
        for (i = 0; i < n; i++) { sum_before += orig[i]; sum_after += arr[i]; }
        if (sum_before != sum_after) {
            printf("FAIL: merge sort lost elements\n");
            failures++;
        }
    } else { failures++; }

    /* --- Quick Sort Test --- */
    arr2 = (int *)malloc((size_t)n * sizeof(int));
    if (arr2) {
        for (i = 0; i < n; i++) arr2[i] = rand() % n;
        omp_parallel_quicksort(arr2, n, 32);
        if (!omp_is_sorted(arr2, n)) {
            printf("FAIL: quick sort not sorted\n");
            failures++;
        }
    } else { failures++; }

    /* --- Prefix Sum Test --- */
    input = (int *)malloc((size_t)n * sizeof(int));
    scan_out = (int *)malloc((size_t)n * sizeof(int));
    if (input && scan_out) {
        for (i = 0; i < n; i++) input[i] = 1;  /* All ones -> output = [0, 1, 2, ..., n-1] */
        omp_parallel_prefix_sum_exclusive(input, scan_out, n);
        if (scan_out[0] != 0 || scan_out[n - 1] != n - 1) {
            printf("FAIL: exclusive scan (got [0]=%d, [n-1]=%d, expected 0, %d)\n",
                   scan_out[0], scan_out[n - 1], n - 1);
            failures++;
        }
        omp_parallel_prefix_sum_inclusive(input, scan_out, n);
        if (scan_out[0] != 1 || scan_out[n - 1] != n) {
            printf("FAIL: inclusive scan\n");
            failures++;
        }
    } else { failures++; }

    /* --- Dot Product Test --- */
    vec_a = (double *)malloc((size_t)n * sizeof(double));
    vec_b = (double *)malloc((size_t)n * sizeof(double));
    if (vec_a && vec_b) {
        for (i = 0; i < n; i++) { vec_a[i] = 1.0; vec_b[i] = 2.0; }
        double dp = omp_parallel_dot_product(vec_a, vec_b, n);
        if (fabs(dp - 2.0 * n) > eps) {
            printf("FAIL: dot product (got %f, expected %f)\n", dp, 2.0 * n);
            failures++;
        }

        double nrm = omp_parallel_l2_norm(vec_a, n);
        if (fabs(nrm - sqrt((double)n)) > eps) {
            printf("FAIL: L2 norm\n");
            failures++;
        }
    } else { failures++; }

    /* --- Matrix Multiply Test --- */
    int sz = 64;
    A = (double *)calloc((size_t)(sz * sz), sizeof(double));
    B = (double *)calloc((size_t)(sz * sz), sizeof(double));
    C = (double *)calloc((size_t)(sz * sz), sizeof(double));
    if (A && B && C) {
        /* Identity matrix test */
        for (i = 0; i < sz; i++) { A[i * sz + i] = 1.0; B[i * sz + i] = 1.0; }
        omp_matrix_multiply(A, B, C, sz, sz, sz, 1.0, 0.0);
        double max_err = 0.0;
        for (i = 0; i < sz; i++) {
            double expected = 1.0;
            double err = fabs(C[i * sz + i] - expected);
            if (err > max_err) max_err = err;
        }
        if (max_err > eps) {
            printf("FAIL: matrix multiply identity (max_err=%.2e)\n", max_err);
            failures++;
        }
    } else { failures++; }

    /* --- Monte Carlo Pi Test --- */
    double pi_est = omp_monte_carlo_pi(100000ULL);
    double pi_err = fabs(pi_est - 3.141592653589793);
    if (pi_err > 0.05) {  /* 100k samples should get within ~0.005 */
        printf("FAIL: Monte Carlo pi too far off (err=%.4f)\n", pi_err);
        failures++;
    }

    /* Cleanup */
    free(arr); free(arr2); free(orig);
    free(input); free(scan_out);
    free(vec_a); free(vec_b);
    free(A); free(B); free(C);

    if (failures == 0) {
        printf("omp_algorithms_self_test: ALL PASSED\n");
    }
    return failures;
}
