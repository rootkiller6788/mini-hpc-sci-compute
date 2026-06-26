/**
 * test_all.c - Comprehensive test suite for mini-openmp-lab
 *
 * Tests all modules: core, algorithms, patterns, memory,
 * parallel_for, reduction_critical, omp_task, thread_affinity, simd_vector.
 *
 * Returns 0 on success, non-zero on failure.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <omp.h>

#include "omp_core.h"
#include "omp_algorithms.h"
#include "omp_patterns.h"
#include "omp_memory.h"
#include "parallel_for.h"
#include "reduction_critical.h"
#include "omp_task.h"
#include "thread_affinity.h"
#include "simd_vector.h"

static int tests_run = 0;
static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) do { \
    tests_run++; \
    printf("  TEST %s ... ", name); \
} while(0)

#define PASS() do { \
    printf("PASS\n"); \
    tests_passed++; \
} while(0)

#define FAIL(msg) do { \
    printf("FAIL: %s\n", msg); \
    tests_failed++; \
} while(0)

#define ASSERT_EQ_INT(a, b, msg) do { \
    if ((a) != (b)) { FAIL(msg); } else { PASS(); } \
} while(0)

#define ASSERT_EQ_DBL(a, b, eps, msg) do { \
    if (fabs((a) - (b)) > (eps)) { \
        printf(" (got %.6f, expected %.6f) ", (a), (b)); \
        FAIL(msg); \
    } else { PASS(); } \
} while(0)

#define ASSERT_TRUE(cond, msg) do { \
    if (!(cond)) { FAIL(msg); } else { PASS(); } \
} while(0)

/* ============================================================
 * L4: Amdahl & Gustafson Law Tests
 * ============================================================ */
static void test_amdahl_law(void)
{
    double s;

    TEST("Amdahl f=0.0 p=4");
    s = omp_amdahl_speedup(0.0, 4);
    ASSERT_EQ_DBL(s, 4.0, 1e-10, "Amdahl f=0 p=4 should be 4.0");

    TEST("Amdahl f=0.5 p=4");
    s = omp_amdahl_speedup(0.5, 4);
    ASSERT_EQ_DBL(s, 1.0 / (0.5 + 0.5 / 4.0), 1e-10, "Amdahl f=0.5 p=4");

    TEST("Amdahl f=1.0 p=4");
    s = omp_amdahl_speedup(1.0, 4);
    ASSERT_EQ_DBL(s, 1.0, 1e-10, "Amdahl f=1.0 should be 1.0");

    TEST("Amdahl invalid f");
    s = omp_amdahl_speedup(-0.1, 4);
    ASSERT_TRUE(s < 0.0, "negative f should return -1");

    TEST("Gustafson f=0.0 p=4");
    s = omp_gustafson_speedup(0.0, 4);
    ASSERT_EQ_DBL(s, 4.0, 1e-10, "Gustafson f=0 p=4 should be 4.0");

    TEST("Gustafson f=0.5 p=4");
    s = omp_gustafson_speedup(0.5, 4);
    ASSERT_EQ_DBL(s, 0.5 + 4.0 * 0.5, 1e-10, "Gustafson f=0.5 p=4");
}

/* ============================================================
 * L3: Optimal Chunk Size Test
 * ============================================================ */
static void test_chunk_size(void)
{
    size_t k;

    TEST("Chunk size basic");
    k = omp_optimal_chunk_size(1000, 4, 0.0);
    ASSERT_TRUE(k >= 1 && k <= 1000, "chunk size in valid range");

    TEST("Chunk size edge zero items");
    k = omp_optimal_chunk_size(0, 4, 1.0);
    ASSERT_TRUE(k == 1, "zero items returns 1");

    TEST("Chunk size edge zero threads");
    k = omp_optimal_chunk_size(100, 0, 1.0);
    ASSERT_TRUE(k == 1, "zero threads returns 1");
}

/* ============================================================
 * L1: Pool Stats Test
 * ============================================================ */
static void test_pool_stats(void)
{
    pool_stats_t stats;

    TEST("Pool stats init");
    omp_pool_stats_init(&stats);
    ASSERT_TRUE(stats.num_threads > 0, "num_threads should be > 0");

    /* Simulate a measurement */
    stats.parallel_time = 0.5;
    stats.num_threads = 4;
    omp_pool_stats_compute(&stats, 1.5);
    ASSERT_TRUE(stats.speedup > 0.0, "speedup should be computed");
}

/* ============================================================
 * L5: Sorting Tests
 * ============================================================ */
static void test_sorting(void)
{
    int n = 1000;
    int *arr = (int *)malloc((size_t)n * sizeof(int));
    int i;

    TEST("Merge sort correctness");
    for (i = 0; i < n; i++) arr[i] = rand() % n;
    omp_parallel_mergesort(arr, n, 32);
    ASSERT_TRUE(omp_is_sorted(arr, n), "merge sort should produce sorted array");

    TEST("Quick sort correctness");
    for (i = 0; i < n; i++) arr[i] = rand() % n;
    omp_parallel_quicksort(arr, n, 32);
    ASSERT_TRUE(omp_is_sorted(arr, n), "quick sort should produce sorted array");

    TEST("Is sorted on sorted array");
    for (i = 0; i < n; i++) arr[i] = i;
    ASSERT_TRUE(omp_is_sorted(arr, n), "sorted array should pass");

    TEST("Is sorted on unsorted array");
    arr[0] = 999;
    ASSERT_TRUE(!omp_is_sorted(arr, n), "unsorted array should fail");

    free(arr);
}

/* ============================================================
 * L5: Prefix Sum Test
 * ============================================================ */
static void test_prefix_sum(void)
{
    int n = 128;
    int *input = (int *)malloc((size_t)n * sizeof(int));
    int *output = (int *)malloc((size_t)n * sizeof(int));
    int i;

    TEST("Exclusive prefix sum of all ones");
    for (i = 0; i < n; i++) input[i] = 1;
    omp_parallel_prefix_sum_exclusive(input, output, n);
    ASSERT_TRUE(output[0] == 0 && output[n-1] == n-1,
                "exclusive scan of ones: [0]=0, [n-1]=n-1");

    TEST("Inclusive prefix sum of all ones");
    omp_parallel_prefix_sum_inclusive(input, output, n);
    ASSERT_TRUE(output[0] == 1 && output[n-1] == n,
                "inclusive scan of ones: [0]=1, [n-1]=n");

    free(input);
    free(output);
}

/* ============================================================
 * L5: Matrix Operations Test
 * ============================================================ */
static void test_matrix_ops(void)
{
    int sz = 64;
    double *A = (double *)calloc((size_t)(sz * sz), sizeof(double));
    double *B = (double *)calloc((size_t)(sz * sz), sizeof(double));
    double *C = (double *)calloc((size_t)(sz * sz), sizeof(double));
    double *x = (double *)malloc((size_t)sz * sizeof(double));
    double *y = (double *)malloc((size_t)sz * sizeof(double));
    int i;

    TEST("Matrix multiply identity");
    for (i = 0; i < sz; i++) { A[i * sz + i] = 1.0; B[i * sz + i] = 1.0; }
    omp_matrix_multiply(A, B, C, sz, sz, sz, 1.0, 0.0);
    double max_err = 0.0;
    for (i = 0; i < sz; i++) {
        double err = fabs(C[i * sz + i] - 1.0);
        if (err > max_err) max_err = err;
    }
    ASSERT_TRUE(max_err < 1e-10, "identity * identity = identity");

    TEST("Matrix-vector multiply");
    for (i = 0; i < sz; i++) x[i] = 1.0;
    omp_matrix_vector_multiply(A, x, y, sz, sz, 1.0, 0.0);
    ASSERT_EQ_DBL(y[0], 1.0, 1e-10, "I * ones = ones");

    free(A); free(B); free(C); free(x); free(y);
}

/* ============================================================
 * L5: Reduction Tests
 * ============================================================ */
static void test_reductions(void)
{
    int n = 1000;
    double *a = (double *)malloc((size_t)n * sizeof(double));
    double *b = (double *)malloc((size_t)n * sizeof(double));
    int i;

    TEST("Dot product");
    for (i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; }
    double dp = omp_parallel_dot_product(a, b, n);
    ASSERT_EQ_DBL(dp, 2.0 * n, 1e-10, "dot(ones, twos) = 2n");

    TEST("L2 norm");
    for (i = 0; i < n; i++) a[i] = 3.0;
    double nrm = omp_parallel_l2_norm(a, n);
    ASSERT_EQ_DBL(nrm, 3.0 * sqrt((double)n), 1e-10, "||3*ones|| = 3*sqrt(n)");

    free(a); free(b);
}

/* ============================================================
 * L5: Histogram Test
 * ============================================================ */
static void test_histogram(void)
{
    int n = 1000;
    double *data = (double *)malloc((size_t)n * sizeof(double));
    int bins[10];
    int i;

    TEST("Histogram uniform");
    for (i = 0; i < n; i++) data[i] = (double)(i % 10);
    omp_parallel_histogram(data, n, bins, 10, 0.0, 10.0);
    int total = 0;
    for (i = 0; i < 10; i++) total += bins[i];
    ASSERT_TRUE(total == n, "all data points accounted in histogram");

    free(data);
}

/* ============================================================
 * L7: Monte Carlo Pi Test
 * ============================================================ */
static void test_monte_carlo_pi(void)
{
    TEST("Monte Carlo pi");
    double pi_est = omp_monte_carlo_pi(100000ULL);
    double err = fabs(pi_est - 3.141592653589793);
    ASSERT_TRUE(err < 0.05, "Monte Carlo pi within 0.05 of true pi");
}

/* ============================================================
 * L3: MapReduce Test
 * ============================================================ */
static int map_id(int v) { return v; }
static int reduce_sum(int a, int b) { return a + b; }
static double map_sq(double v) { return v * v; }
static double reduce_add(double a, double b) { return a + b; }

static void test_mapreduce(void)
{
    int n = 100;
    int *idata = (int *)malloc((size_t)n * sizeof(int));
    double *ddata = (double *)malloc((size_t)n * sizeof(double));
    int i;

    TEST("MapReduce int sum of 1..100");
    for (i = 0; i < n; i++) idata[i] = i + 1;
    int result = omp_mapreduce_int(idata, n, map_id, reduce_sum, 0);
    ASSERT_EQ_INT(result, n * (n + 1) / 2, "sum 1..100 = 5050");

    TEST("MapReduce double sum of squares");
    for (i = 0; i < n; i++) ddata[i] = (double)(i + 1);
    double dresult = omp_mapreduce_double(ddata, n, map_sq, reduce_add, 0.0);
    double expected = 0.0;
    for (i = 0; i < n; i++) expected += (double)((i+1)*(i+1));
    ASSERT_EQ_DBL(dresult, expected, 1e-10, "sum of squares");

    free(idata);
    free(ddata);
}

/* ============================================================
 * L3: Work Queue Test
 * ============================================================ */
static void test_work_queue(void)
{
    omp_work_queue_t q;
    omp_work_item_t item;
    int i, ok;

    TEST("Work queue push/pop");
    omp_work_queue_init(&q, 16);
    ok = 1;
    for (i = 0; i < 10; i++) {
        item.work_id = i;
        item.priority = 0;
        if (omp_work_queue_push(&q, item) != 0) ok = 0;
    }
    for (i = 0; i < 10; i++) {
        if (omp_work_queue_pop(&q, &item) != 0) ok = 0;
        if (item.work_id != i) ok = 0;
    }
    if (omp_work_queue_pop(&q, &item) != -1) ok = 0;
    omp_work_queue_destroy(&q);
    ASSERT_TRUE(ok, "work queue FIFO order");

    TEST("Work queue empty pop");
    omp_work_queue_init(&q, 4);
    ok = (omp_work_queue_pop(&q, &item) == -1);
    omp_work_queue_destroy(&q);
    ASSERT_TRUE(ok, "empty queue returns -1");
}

/* ============================================================
 * L6: String Search Test
 * ============================================================ */
static void test_string_search(void)
{
    const char *text = "the quick brown fox jumps over the lazy dog";

    TEST("String search 'the'");
    int m = omp_parallel_string_search(text, (int)strlen(text), "the");
    ASSERT_EQ_INT(m, 2, "two occurrences of 'the'");

    TEST("String search no match");
    m = omp_parallel_string_search(text, (int)strlen(text), "xyz");
    ASSERT_EQ_INT(m, 0, "no match for 'xyz'");

    TEST("Word count");
    int wc, uc;
    wc = omp_parallel_word_count(text, (int)strlen(text), &uc);
    ASSERT_EQ_INT(wc, 9, "9 words in sentence");
}

/* ============================================================
 * L8: Memory & STREAM Test
 * ============================================================ */
static void test_memory_ops(void)
{
    int n = 1024;
    double *a = (double *)malloc((size_t)n * sizeof(double));
    double *b = (double *)malloc((size_t)n * sizeof(double));
    double *c = (double *)malloc((size_t)n * sizeof(double));
    int i;

    TEST("STREAM triad correctness");
    for (i = 0; i < n; i++) { b[i] = 1.0; c[i] = 2.0; }
    double bw = omp_stream_triad_bench(a, b, c, n, 3.0, 2);
    double max_err = 0.0;
    for (i = 0; i < n; i++) {
        double err = fabs(a[i] - 7.0);
        if (err > max_err) max_err = err;
    }
    ASSERT_TRUE(max_err < 1e-10 && bw > 0.0, "a[i]=b[i]+3*c[i] => 7.0");

    TEST("Cache line size");
    int cls = omp_cache_line_size();
    ASSERT_TRUE(cls >= 64 && cls <= 256, "cache line in plausible range");

    free(a); free(b); free(c);
}

/* ============================================================
 * L8: Cache-Oblivious Transpose Test
 * ============================================================ */
static void test_transpose(void)
{
    int sz = 64;
    double *mat = (double *)malloc((size_t)(sz * sz) * sizeof(double));
    int i, j, ok;

    TEST("Cache-oblivious transpose");
    for (i = 0; i < sz; i++)
        for (j = 0; j < sz; j++)
            mat[i * sz + j] = (double)(i * sz + j);
    omp_cache_oblivious_transpose(mat, sz, sz);
    ok = 1;
    for (i = 0; i < sz && ok; i++)
        for (j = 0; j < sz && ok; j++)
            if (fabs(mat[j * sz + i] - (double)(i * sz + j)) > 1e-10)
                ok = 0;
    ASSERT_TRUE(ok, "transposed matrix elements correct");

    free(mat);
}

/* ============================================================
 * Self-test integration
 * ============================================================ */
static void test_self_tests(void)
{
    TEST("omp_algorithms_self_test");
    int r = omp_algorithms_self_test();
    ASSERT_TRUE(r == 0, "algorithms self-test passes");

    TEST("omp_patterns_self_test");
    r = omp_patterns_self_test();
    ASSERT_TRUE(r == 0, "patterns self-test passes");

    TEST("omp_memory_self_test");
    r = omp_memory_self_test();
    ASSERT_TRUE(r == 0, "memory self-test passes");
}

/* ============================================================
 * Main
 * ============================================================ */
int main(void)
{
    printf("========================================\n");
    printf("  mini-openmp-lab Test Suite\n");
    printf("  OpenMP version: %d\n", _OPENMP);
    printf("  Max threads:    %d\n", omp_get_max_threads());
    printf("  Num procs:      %d\n", omp_get_num_procs());
    printf("========================================\n\n");

    test_amdahl_law();
    test_chunk_size();
    test_pool_stats();
    test_sorting();
    test_prefix_sum();
    test_matrix_ops();
    test_reductions();
    test_histogram();
    test_monte_carlo_pi();
    test_mapreduce();
    test_work_queue();
    test_string_search();
    test_memory_ops();
    test_transpose();
    test_self_tests();

    printf("\n========================================\n");
    printf("  Results: %d run, %d passed, %d failed\n",
           tests_run, tests_passed, tests_failed);
    printf("========================================\n");

    return (tests_failed > 0) ? 1 : 0;
}
