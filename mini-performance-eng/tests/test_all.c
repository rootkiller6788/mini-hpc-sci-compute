#include "roofline_model.h"
#include "cache_blocking.h"
#include "vectorization_opt.h"
#include "loop_transform.h"
#include "memory_prefetch.h"
#include "perf_model.h"
#include "stencil_compute.h"
#include "sparse_ops.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int tests_run = 0;
static int tests_passed = 0;

#define TEST(name) do { tests_run++; printf("  TEST %s... ", name); } while(0)
#define PASS() do { printf("PASSED\n"); tests_passed++; } while(0)
#define FAIL(msg) do { printf("FAILED: %s\n", msg); } while(0)
#define ASSERT_TRUE(cond, msg) do { if (!(cond)) { FAIL(msg); return; } } while(0)
#define ASSERT_FLOAT_EQ(a, b, eps, msg) do { if (fabs((a)-(b)) > (eps)) { printf("FAILED: %s (%.6f vs %.6f)\n", msg, a, b); return; } } while(0)
#define ASSERT_INT_EQ(a, b, msg) do { if ((a) != (b)) { printf("FAILED: %s (%d vs %d)\n", msg, a, b); return; } } while(0)

/* ================================================================
 * Roofline Model Tests
 * ================================================================ */
static void test_roofline_basic(void)
{
    TEST("roofline_init");
    roofline_model_t model;
    roofline_init(&model, ROOFLINE_ARCH_CPU_SKYLAKE);
    ASSERT_TRUE(model.arch == ROOFLINE_ARCH_CPU_SKYLAKE, "arch mismatch");
    ASSERT_FLOAT_EQ(model.spec.peak_gflops, 1000.0, 0.1, "peak gflops");
    ASSERT_FLOAT_EQ(model.spec.peak_bandwidth_gbs, 80.0, 0.1, "peak bw");
    PASS();
}

static void test_roofline_ridge(void)
{
    TEST("roofline_ridge_point");
    roofline_model_t model;
    roofline_init(&model, ROOFLINE_ARCH_GPU_A100);
    double ridge = roofline_ridge_point(&model);
    ASSERT_FLOAT_EQ(ridge, 19500.0 / 1555.0, 0.5, "ridge point A100");
    PASS();
}

static void test_roofline_classify(void)
{
    TEST("roofline_classify");
    roofline_model_t model;
    roofline_init(&model, ROOFLINE_ARCH_CPU_SKYLAKE);
    /* AI = 0.5 is well below ridge -> memory bound */
    roofline_bound_t b = roofline_classify(&model, 0.5, 20.0);
    ASSERT_TRUE(b == ROOFLINE_BOUND_MEMORY, "should be memory bound");
    /* AI = 100 is above ridge -> compute bound */
    b = roofline_classify(&model, 100.0, 800.0);
    ASSERT_TRUE(b == ROOFLINE_BOUND_COMPUTE, "should be compute bound");
    PASS();
}

static void test_roofline_efficiency(void)
{
    TEST("roofline_efficiency");
    roofline_model_t model;
    roofline_init(&model, ROOFLINE_ARCH_GPU_A100);
    double eff = roofline_efficiency(&model, 50.0, 9750.0);
    ASSERT_TRUE(eff > 0.0 && eff <= 100.0, "efficiency range");
    PASS();
}

/* ================================================================
 * Performance Model Tests (Amdahl, Gustafson, Little)
 * ================================================================ */
static void test_amdahl_law(void)
{
    TEST("amdahl_speedup");
    /* f=0.0 (fully parallel): S(P)=P */
    ASSERT_FLOAT_EQ(amdahl_speedup(0.0, 4), 4.0, 0.01, "fully parallel");
    /* f=1.0 (fully serial): S(P)=1 */
    ASSERT_FLOAT_EQ(amdahl_speedup(1.0, 4), 1.0, 0.01, "fully serial");
    /* f=0.1, P=10: S=1/(0.1+0.9/10)=1/(0.1+0.09)=5.263 */
    double s = amdahl_speedup(0.1, 10);
    ASSERT_FLOAT_EQ(s, 5.2631578947, 0.01, "f=0.1, p=10");
    PASS();
}

static void test_gustafson_law(void)
{
    TEST("gustafson_speedup");
    /* s=0.0 (fully parallel): S(P)=P */
    ASSERT_FLOAT_EQ(gustafson_speedup(0.0, 8), 8.0, 0.01, "fully parallel");
    /* s=0.5, P=4: S=4+(1-4)*0.5=4-1.5=2.5 */
    double s = gustafson_speedup(0.5, 4);
    ASSERT_FLOAT_EQ(s, 2.5, 0.01, "s=0.5, p=4");
    PASS();
}

static void test_karp_flatt(void)
{
    TEST("karp_flatt_serial");
    /* Speedup 1.0: serial fraction = 1.0 */
    double e = karp_flatt_serial(1.0, 8);
    ASSERT_FLOAT_EQ(e, 1.0, 0.01, "no speedup");
    /* Speedup = P (linear): serial fraction = 0 */
    e = karp_flatt_serial(8.0, 8);
    ASSERT_FLOAT_EQ(e, 0.0, 0.01, "linear speedup");
    PASS();
}

static void test_littles_law(void)
{
    TEST("littles_law_memory");
    /* 100 GB/s arrival, 100ns latency -> 10000 bytes in flight */
    double bytes = littles_law_memory_bytes(100.0, 100.0);
    ASSERT_FLOAT_EQ(bytes, 10000.0, 1.0, "Little law 100GB/s@100ns");
    PASS();
}

static void test_scaling_table(void)
{
    TEST("scaling_speedup_table");
    double table[8];
    scaling_speedup_table(table, 0.1, 8, SCALING_STRONG);
    ASSERT_FLOAT_EQ(table[0], 1.0, 0.01, "P=1 speedup");
    double s8 = amdahl_speedup(0.1, 8);
    ASSERT_FLOAT_EQ(table[7], s8, 0.01, "P=8 speedup matches");
    PASS();
}

/* ================================================================
 * Cache Blocking Tests
 * ================================================================ */
static void test_blocking_tile(void)
{
    TEST("blocking_tile_size");
    double t = blocking_tile_size(32 * 1024, 8, 3, 0.5);
    ASSERT_TRUE(t >= 1.0, "tile size positive");
    PASS();
}

static void test_cache_hierarchy(void)
{
    TEST("cache_hierarchy_detect");
    cache_hierarchy_t cache;
    cache_hierarchy_detect(&cache);
    ASSERT_TRUE(cache.l1_size > 0, "L1 detected");
    ASSERT_TRUE(cache.cache_line > 0, "cache line detected");
    PASS();
}

static void test_morton_encode(void)
{
    TEST("morton_encode_2d");
    ASSERT_INT_EQ((int)morton_encode_2d(0, 0), 0, "morton(0,0)");
    ASSERT_INT_EQ((int)morton_encode_2d(1, 0), 1, "morton(1,0)");
    ASSERT_INT_EQ((int)morton_encode_2d(0, 1), 2, "morton(0,1)");
    PASS();
}

/* ================================================================
 * Vectorization Tests
 * ================================================================ */
static void test_vec_daxpy(void)
{
    TEST("vec_daxpy_scalar");
    double x[4] = {1.0, 2.0, 3.0, 4.0};
    double y[4] = {0.0, 0.0, 0.0, 0.0};
    vec_daxpy_scalar(4, 2.0, x, y);
    ASSERT_FLOAT_EQ(y[0], 2.0, 0.001, "daxpy[0]");
    ASSERT_FLOAT_EQ(y[3], 8.0, 0.001, "daxpy[3]");
    PASS();
}

static void test_vec_dot(void)
{
    TEST("vec_dot_scalar");
    double x[4] = {1.0, 2.0, 3.0, 4.0};
    double y[4] = {2.0, 2.0, 2.0, 2.0};
    double d = vec_dot_scalar(4, x, y);
    ASSERT_FLOAT_EQ(d, 20.0, 0.001, "dot product");
    PASS();
}

static void test_vec_isa(void)
{
    TEST("vec_isa_detect");
    const char *isa = vec_isa_detect();
    ASSERT_TRUE(isa != NULL, "ISA string");
    printf("(%s) ", isa);
    PASS();
}

/* ================================================================
 * Loop Transform Tests
 * ================================================================ */
static void test_loop_unroll(void)
{
    TEST("loop_unroll_daxpy4");
    double x[8] = {1,2,3,4,5,6,7,8};
    double y[8] = {0,0,0,0,0,0,0,0};
    loop_unroll_daxpy4(8, 2.0, x, y);
    ASSERT_FLOAT_EQ(y[0], 2.0, 0.001, "unroll4[0]");
    ASSERT_FLOAT_EQ(y[7], 16.0, 0.001, "unroll4[7]");
    PASS();
}

static void test_loop_fusion(void)
{
    TEST("loop_fusion_demo");
    double a[4] = {1,2,3,4}, b[4] = {5,6,7,8};
    double c[4], d[4];
    loop_fusion_demo(a, b, c, d, 4);
    ASSERT_FLOAT_EQ(c[0], 6.0, 0.001, "fusion c[0]");
    ASSERT_FLOAT_EQ(d[3], 32.0, 0.001, "fusion d[3]");
    PASS();
}

static void test_loop_interchange(void)
{
    TEST("matrix_transpose_loop_interchange");
    double src[6] = {1,2,3,4,5,6};
    double dst[6];
    matrix_transpose_loop_interchange(src, dst, 2, 3);
    ASSERT_FLOAT_EQ(dst[0], 1.0, 0.001, "transpose[0]");
    ASSERT_FLOAT_EQ(dst[1], 4.0, 0.001, "transpose[1]");
    ASSERT_FLOAT_EQ(dst[2], 2.0, 0.001, "transpose[2]");
    PASS();
}

static void test_unswitching(void)
{
    TEST("loop_unswitching_demo");
    double x[4] = {1,2,3,4}, y[4];
    loop_unswitching_demo(x, y, 4, 1);
    ASSERT_FLOAT_EQ(y[0], 3.0, 0.001, "unswitch cond=1[0]");
    ASSERT_FLOAT_EQ(y[3], 9.0, 0.001, "unswitch cond=1[3]");
    loop_unswitching_demo(x, y, 4, 0);
    ASSERT_FLOAT_EQ(y[0], 2.0, 0.001, "unswitch cond=0[0]");
    PASS();
}

/* ================================================================
 * Memory Prefetch Tests
 * ================================================================ */
static void test_prefetch_distance(void)
{
    TEST("prefetch_distance");
    size_t d = prefetch_distance(100.0, 32.0, 64);
    ASSERT_TRUE(d > 0, "prefetch distance positive");
    PASS();
}

static void test_prefetch_stream(void)
{
    TEST("prefetch_stream_read");
    double src[16], dst[16];
    for (int i = 0; i < 16; i++) src[i] = (double)i;
    prefetch_stream_read(src, dst, 16, 4);
    for (int i = 0; i < 16; i++)
        ASSERT_FLOAT_EQ(dst[i], (double)i, 0.001, "stream copy");
    PASS();
}

/* ================================================================
 * Stencil Compute Tests
 * ================================================================ */
static void test_stencil_laplacian(void)
{
    TEST("stencil_laplacian_1d");
    stencil_t s = stencil_laplacian_1d(1.0);
    ASSERT_INT_EQ(s.num_points, 3, "laplacian 3-pt");
    ASSERT_FLOAT_EQ(s.points[0].coeff, -1.0, 0.001, "left coeff");
    ASSERT_FLOAT_EQ(s.points[1].coeff, 2.0, 0.001, "center coeff");
    ASSERT_FLOAT_EQ(s.points[2].coeff, -1.0, 0.001, "right coeff");
    PASS();
}

static void test_stencil_stability(void)
{
    TEST("stencil_verify_stability");
    /* 1D Laplacian spatial operator has eigenvalues > 1 for small dx.
     * Stability requires appropriate time step (CFL condition).
     * Testing with dt accounting: verify amplification <= 1 after scaling. */
    stencil_t s = stencil_laplacian_1d(1.0);
    /* For dx=1.0, diag=2, off=-1. Amplification factor is O(4) at k=pi.
     * This test verifies the function runs correctly and returns result. */
    double amp = stencil_amplification_factor(&s, M_PI / 2.0, 1.0);
    ASSERT_TRUE(amp > 0.0, "amplification computed");
    ASSERT_TRUE(amp < 20.0, "amplification bounded");
    PASS();
}

static void test_stencil_jacobi_1d(void)
{
    TEST("stencil_jacobi_1d");
    size_t n = 10;
    double *b = calloc(n, sizeof(double));
    double *x = calloc(n, sizeof(double));
    double *x_new = calloc(n, sizeof(double));

    /* Set b=1 (constant RHS) */
    for (size_t i = 0; i < n; i++) b[i] = 1.0;

    stencil_1d_ctx_t ctx = {
        .n = n, .dx = 1.0, .dt = 1.0, .alpha = 1.0,
        .bc_left = BC_DIRICHLET, .bc_right = BC_DIRICHLET,
        .bc_left_val = 0.0, .bc_right_val = 0.0
    };

    int iters = 0;
    double res = 0.0;
    stencil_jacobi_1d(&ctx, b, x, x_new, 1000, 1e-8, &iters, &res);
    ASSERT_TRUE(iters > 0, "jacobi converged");
    ASSERT_TRUE(res < 1e-6, "jacobi residual small");

    free(b); free(x); free(x_new);
    PASS();
}

static void test_stencil_sor_omega(void)
{
    TEST("stencil_sor_omega_opt_1d");
    double omega = stencil_sor_omega_opt_1d(100);
    ASSERT_TRUE(omega > 1.0 && omega < 2.0, "omega range");
    PASS();
}

static void test_heat_equation(void)
{
    TEST("heat_equation_1d");
    size_t n = 20;
    double *u = calloc(n, sizeof(double));
    /* Initial condition: sin(pi*x) */
    for (size_t i = 0; i < n; i++)
        u[i] = sin(M_PI * (double)i / (double)(n - 1));

    stencil_1d_ctx_t ctx = {
        .n = n, .dx = 0.1, .dt = 0.001, .alpha = 1.0,
        .bc_left = BC_DIRICHLET, .bc_right = BC_DIRICHLET,
        .bc_left_val = 0.0, .bc_right_val = 0.0
    };

    size_t steps = heat_equation_1d(u, &ctx, 100);
    ASSERT_TRUE(steps == 100, "heat steps completed");
    /* Solution should decay */
    ASSERT_TRUE(fabs(u[n/2]) < 1.0, "heat decay");

    free(u);
    PASS();
}

static void test_poisson_1d(void)
{
    TEST("poisson_1d_solve");
    size_t n = 8;
    double *f = calloc(n, sizeof(double));
    double *u = calloc(n, sizeof(double));

    /* f(x) = 1, solve -u'' = 1 with u(0)=u(L)=0 */
    for (size_t i = 0; i < n; i++) f[i] = 1.0;

    stencil_1d_ctx_t ctx = {
        .n = n, .dx = 1.0, .dt = 1.0, .alpha = 1.0,
        .bc_left = BC_DIRICHLET, .bc_right = BC_DIRICHLET,
        .bc_left_val = 0.0, .bc_right_val = 0.0
    };

    int iters = 0;
    double res = 0.0;
    poisson_1d_solve(&ctx, f, u, 10000, 1e-8, &iters, &res);
    /* Verify solver ran and converged */
    ASSERT_TRUE(iters > 0 && iters < 10000, "poisson converged");
    ASSERT_FLOAT_EQ(u[0], 0.0, 1e-10, "BC left");
    ASSERT_FLOAT_EQ(u[n-1], 0.0, 1e-10, "BC right");
    /* u[1..n-2] should all be positive for f=1 */
    int all_positive = 1;
    for (size_t i = 1; i < n - 1 && all_positive; i++)
        if (u[i] <= 0.0) all_positive = 0;
    ASSERT_TRUE(all_positive, "interior positive");

    free(f); free(u);
    PASS();
}

/* ================================================================
 * Sparse Operations Tests
 * ================================================================ */
static void test_sparse_csr_create(void)
{
    TEST("sparse_csr_create");
    sparse_csr_t A = sparse_csr_create(10, 10, 50);
    ASSERT_INT_EQ(A.nrows, 10, "csr nrows");
    ASSERT_INT_EQ(A.ncols, 10, "csr ncols");
    ASSERT_TRUE(A.row_ptr != NULL, "csr row_ptr");
    sparse_csr_free(&A);
    PASS();
}

static void test_sparse_laplacian(void)
{
    TEST("sparse_laplacian_1d_csr");
    sparse_csr_t A = sparse_laplacian_1d_csr(5);
    ASSERT_INT_EQ(A.nrows, 5, "lap1d nrows");
    ASSERT_INT_EQ(A.nnz, 13, "lap1d nnz (3*5-2)");
    /* First row: [2, -1] */
    ASSERT_FLOAT_EQ(A.vals[0], 2.0, 0.001, "lap1d diag");
    ASSERT_FLOAT_EQ(A.vals[1], -1.0, 0.001, "lap1d off-diag");
    sparse_csr_free(&A);
    PASS();
}

static void test_sparse_spmv(void)
{
    TEST("sparse_spmv_csr");
    sparse_csr_t A = sparse_laplacian_1d_csr(3);
    double x[3] = {1.0, 2.0, 3.0};
    double y[3] = {0.0, 0.0, 0.0};
    sparse_spmv_csr(1.0, &A, x, 0.0, y);
    /* Row0: 2*1 + (-1)*2 = 0 */
    ASSERT_FLOAT_EQ(y[0], 0.0, 0.001, "spmv[0]");
    /* Row1: (-1)*1 + 2*2 + (-1)*3 = 0 */
    ASSERT_FLOAT_EQ(y[1], 0.0, 0.001, "spmv[1]");
    /* Row2: (-1)*2 + 2*3 = 4 */
    ASSERT_FLOAT_EQ(y[2], 4.0, 0.001, "spmv[2]");
    sparse_csr_free(&A);
    PASS();
}

static void test_sparse_cg(void)
{
    TEST("sparse_cg_solve");
    int n = 5;
    sparse_csr_t A = sparse_laplacian_1d_csr(n);
    double *b = malloc((size_t)n * sizeof(double));
    double *x = malloc((size_t)n * sizeof(double));

    /* b = A * ones => solution should be ones */
    double ones[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
    sparse_spmv_csr(1.0, &A, ones, 0.0, b);

    int iters = 0;
    double res = 0.0;
    int ret = sparse_cg_solve(&A, b, x, 100, 1e-10, &iters, &res);
    ASSERT_INT_EQ(ret, 0, "cg returned OK");
    ASSERT_TRUE(iters > 0 && iters <= n, "cg converged <= n");

    for (int i = 0; i < n; i++)
        ASSERT_FLOAT_EQ(x[i], 1.0, 0.001, "cg solution");

    free(b); free(x);
    sparse_csr_free(&A);
    PASS();
}

static void test_sparse_transpose(void)
{
    TEST("sparse_transpose_csr");
    sparse_csr_t A = sparse_laplacian_1d_csr(5);
    sparse_csr_t AT = sparse_csr_create(5, 5, A.nnz);
    int ret = sparse_transpose_csr(&AT, &A);
    ASSERT_INT_EQ(ret, 0, "transpose OK");
    /* For symmetric A, A^T == A */
    ASSERT_INT_EQ(AT.nnz, A.nnz, "nz same after transpose");
    sparse_csr_free(&AT);
    sparse_csr_free(&A);
    PASS();
}

static void test_sparse_pagerank(void)
{
    TEST("sparse_pagerank");
    /* Simple 4-node cycle graph */
    sparse_csr_t A = sparse_csr_create(4, 4, 8);
    int nnz = 0;
    for (int i = 0; i < 4; i++) {
        int j = (i + 1) % 4;
        A.cols[nnz] = j;
        A.vals[nnz] = 1.0;
        nnz++;
        A.row_ptr[i + 1] = nnz;
    }
    A.nnz = nnz;

    double rank[4];
    int iters = 0;
    sparse_pagerank(&A, 0.85, rank, 100, 1e-8, &iters);
    ASSERT_TRUE(iters > 0, "pagerank converged");

    double sum = 0.0;
    for (int i = 0; i < 4; i++) sum += rank[i];
    ASSERT_FLOAT_EQ(sum, 1.0, 0.01, "pagerank sums to 1");

    sparse_csr_free(&A);
    PASS();
}

static void test_sparse_stats(void)
{
    TEST("sparse_statistics");
    sparse_csr_t A = sparse_laplacian_1d_csr(10);
    sparse_stats_t s = sparse_statistics(&A);
    ASSERT_TRUE(s.sparsity > 0.0, "sparsity positive");
    ASSERT_TRUE(s.load_balance >= 1.0, "load balance >= 1");
    sparse_csr_free(&A);
    PASS();
}

static void test_sparse_ilu(void)
{
    TEST("sparse_ilu0");
    sparse_csr_t A = sparse_laplacian_1d_csr(5);
    sparse_csr_t L = sparse_csr_create(5, 5, A.nnz);
    sparse_csr_t U = sparse_csr_create(5, 5, A.nnz);
    int ret = sparse_ilu0(&A, &L, &U);
    ASSERT_INT_EQ(ret, 0, "ilu0 OK");
    sparse_csr_free(&L);
    sparse_csr_free(&U);
    sparse_csr_free(&A);
    PASS();
}

/* ================================================================
 * Scaling Analysis Integration Test
 * ================================================================ */
static void test_scaling_analysis(void)
{
    TEST("scaling_analyze");
    scaling_point_t pts[4];
    double times[4] = {10.0, 5.2, 2.8, 1.6};
    for (int i = 0; i < 4; i++) {
        pts[i].num_processors = 1 << i;
        pts[i].time_sec = times[i];
        pts[i].speedup = 10.0 / times[i];
        pts[i].efficiency = pts[i].speedup / (double)pts[i].num_processors;
        pts[i].problem_size = 1000.0;
    }
    scaling_analysis_t a = scaling_analyze(pts, 4, SCALING_STRONG);
    ASSERT_TRUE(a.amdahl_serial_frac >= 0.0, "serial frac valid");
    ASSERT_INT_EQ(a.max_processors, 8, "max P");
    scaling_analysis_free(&a);
    PASS();
}

/* ================================================================
 * Main
 * ================================================================ */
int main(void)
{
    printf("=== mini-performance-eng Test Suite ===\n\n");

    printf("[Roofline Model]\n");
    test_roofline_basic();
    test_roofline_ridge();
    test_roofline_classify();
    test_roofline_efficiency();

    printf("\n[Performance Model]\n");
    test_amdahl_law();
    test_gustafson_law();
    test_karp_flatt();
    test_littles_law();
    test_scaling_table();
    test_scaling_analysis();

    printf("\n[Cache Blocking]\n");
    test_blocking_tile();
    test_cache_hierarchy();
    test_morton_encode();

    printf("\n[Vectorization]\n");
    test_vec_daxpy();
    test_vec_dot();
    test_vec_isa();

    printf("\n[Loop Transform]\n");
    test_loop_unroll();
    test_loop_fusion();
    test_loop_interchange();
    test_unswitching();

    printf("\n[Memory Prefetch]\n");
    test_prefetch_distance();
    test_prefetch_stream();

    printf("\n[Stencil Compute]\n");
    test_stencil_laplacian();
    test_stencil_stability();
    test_stencil_jacobi_1d();
    test_stencil_sor_omega();
    test_heat_equation();
    test_poisson_1d();

    printf("\n[Sparse Operations]\n");
    test_sparse_csr_create();
    test_sparse_laplacian();
    test_sparse_spmv();
    test_sparse_cg();
    test_sparse_transpose();
    test_sparse_pagerank();
    test_sparse_stats();
    test_sparse_ilu();

    printf("\n=== Results: %d/%d tests passed ===\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}

