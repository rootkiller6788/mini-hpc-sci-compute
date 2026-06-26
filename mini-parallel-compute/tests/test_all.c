#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <pthread.h>

#include "data_task_parallel.h"
#include "loop_parallel.h"
#include "fork_join_model.h"
#include "amdahl_gustafson.h"
#include "c10k_patterns.h"
#include "barrier_sync.h"
#include "lock_free_ds.h"
#include "coherence_model.h"
#include "roofline_model.h"

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) do { printf("  TEST: %-55s ", name); } while(0)
#define PASS() do { printf("PASSED\n"); tests_passed++; } while(0)
#define FAIL(msg) do { printf("FAILED - %s\n", msg); tests_failed++; } while(0)
#define CHECK(cond, msg) do { if (!(cond)) { FAIL(msg); return; } } while(0)

static void inc_fn(void *elem, void *ctx)
{
    (void)ctx;
    *(int *)elem += 1;
}

static void sum_fn(const void *a, const void *b, void *r, void *ctx)
{
    (void)ctx;
    *(int *)r = *(const int *)a + *(const int *)b;
}

static void add_scan_fn(const void *l, const void *r, void *o, void *ctx)
{
    (void)ctx;
    *(int *)o = *(const int *)l + *(const int *)r;
}

static void task_fn(task_node_t *n, void *ctx)
{
    (void)n;
    (*(int *)ctx)++;
}

/* ---- Data & Task Parallelism ---- */

static void test_dp_map(void)
{
    TEST("dp_map_sequential applies function to all elements");
    int d[] = {1, 2, 3, 4, 5};
    dp_map_sequential(d, 5, sizeof(int), inc_fn, NULL);
    CHECK(d[0] == 2, "elem 0 not incremented");
    CHECK(d[4] == 6, "elem 4 not incremented");
    PASS();
}

static void test_dp_reduce(void)
{
    TEST("dp_reduce_sequential sums elements");
    int d[] = {1, 2, 3, 4, 5};
    int r = 0;
    dp_reduce_sequential(d, 5, sizeof(int), &r, sum_fn, NULL);
    CHECK(r == 15, "sum should be 15");
    PASS();
}

static void test_dp_scan_ex(void)
{
    TEST("dp_scan_exclusive prefix sums");
    int in[]  = {1, 2, 3, 4, 5};
    int out[5] = {0};
    dp_scan_exclusive(in, out, 5, sizeof(int), add_scan_fn, NULL);
    CHECK(out[0] == 0, "ex[0]=0");
    CHECK(out[1] == 1, "ex[1]=1");
    CHECK(out[2] == 3, "ex[2]=3");
    CHECK(out[3] == 6, "ex[3]=6");
    CHECK(out[4] == 10, "ex[4]=10");
    PASS();
}

static void test_dp_scan_in(void)
{
    TEST("dp_scan_inclusive prefix sums");
    int in[]  = {1, 2, 3, 4, 5};
    int out[5] = {0};
    dp_scan_inclusive(in, out, 5, sizeof(int), add_scan_fn, NULL);
    CHECK(out[0] == 1, "in[0]=1");
    CHECK(out[4] == 15, "in[4]=15");
    PASS();
}

static void test_dp_chunks(void)
{
    TEST("dp_split_chunks distribution");
    int d[10];
    data_chunk_t ch[3];
    int n = dp_split_chunks(d, 10, sizeof(int), 3, ch);
    CHECK(n == 3, "3 chunks");
    CHECK(ch[0].count + ch[1].count + ch[2].count == 10, "total 10");
    PASS();
}

static void test_amdahl(void)
{
    TEST("Amdahl speedup formula");
    double s = amdahl_speedup(0.95, 16);
    CHECK(s > 1.0 && s < 16.0, "1 < S < 16");
    CHECK(amdahl_speedup(0.0, 100) == 1.0, "0% parallel -> 1");
    PASS();
}

static void test_gustafson(void)
{
    TEST("Gustafson scaled speedup");
    double s = gustafson_speedup(0.95, 16);
    CHECK(s > 10.0, "high speedup for 95%");
    CHECK(gustafson_speedup(1.0, 16) == 16.0, "100% -> N");
    PASS();
}

static void test_task_graph(void)
{
    TEST("Task DAG topological sort (Kahn)");
    task_node_t n[3];
    for (int i = 0; i < 3; i++) {
        memset(&n[i], 0, sizeof(n[i]));
        n[i].id = i;
        n[i].work = task_fn;
    }
    task_graph_add_edge(&n[0], &n[1]);
    task_graph_add_edge(&n[1], &n[2]);
    task_node_t *arr[3] = {&n[0], &n[1], &n[2]};
    task_node_t **sorted = NULL;
    int cnt = task_graph_topo_sort(arr, 3, &sorted);
    CHECK(cnt == 3, "3 nodes sorted");
    if (sorted) {
        CHECK(sorted[0]->id == 0, "first id 0");
        CHECK(sorted[1]->id == 1, "second id 1");
        CHECK(sorted[2]->id == 2, "third id 2");
        free(sorted);
    }
    PASS();
}

static void test_pipeline(void)
{
    TEST("Pipeline stage push/pop");
    pipeline_stage_t s;
    int in = 42, out = 0;
    pipeline_stage_init(&s, "t", sizeof(int), 4);
    CHECK(pipeline_stage_push(&s, &in, sizeof(int)) == 0, "push ok");
    CHECK(s.count == 1, "count=1");
    CHECK(pipeline_stage_pop(&s, &out, sizeof(int)) == 0, "pop ok");
    CHECK(out == 42, "val=42");
    free(s.queue);
    PASS();
}

/* ---- Fork-Join ---- */

static void test_deque_ops(void)
{
    TEST("Deque push/pop/steal");
    fj_deque_t dq;
    fj_task_t ti, to;
    fj_deque_init(&dq);
    CHECK(fj_deque_empty(&dq), "empty init");
    ti.func = (fj_work_fn)0x1; ti.arg = NULL;
    CHECK(fj_deque_push_bottom(&dq, ti) == 0, "push ok");
    CHECK(fj_deque_pop_bottom(&dq, &to) == 0, "pop ok");
    CHECK(to.func == ti.func, "match");
    PASS();
}

static void test_deque_steal(void)
{
    TEST("Deque steal top");
    fj_deque_t dq;
    fj_task_t t1, t2, out;
    fj_deque_init(&dq);
    t1.func = (fj_work_fn)0x100; t2.func = (fj_work_fn)0x200;
    t1.arg = t2.arg = NULL;
    fj_deque_push_bottom(&dq, t1);
    fj_deque_push_bottom(&dq, t2);
    CHECK(fj_deque_steal_top(&dq, &out) == 0, "steal ok");
    CHECK(out.func == t1.func, "steals oldest");
    PASS();
}

static void sw_fn(void *arg) { (*(int *)arg)++; }

static void test_fj_direct(void)
{
    TEST("Direct fork/join");
    int c[4] = {0};
    void *a[4] = {&c[0], &c[1], &c[2], &c[3]};
    int r = fj_fork_join_direct(4, sw_fn, a);
    CHECK(r == 0, "fj ok");
    CHECK(c[0] == 1 && c[3] == 1, "all workers ran");
    PASS();
}

static void pc_fn(void *arg)
{
    __sync_fetch_and_add((int *)arg, 1);
}

static void test_pool(void)
{
    TEST("Thread pool fork-join");
    fj_thread_pool_t p;
    int c = 0;
    void *a[8]; for (int i = 0; i < 8; i++) a[i] = &c;
    if (fj_pool_init(&p, 4) != 0) { FAIL("init"); return; }
    int r = fj_pool_fork_join(&p, pc_fn, a, 8);
    CHECK(r == 0, "fj pool ok");
    CHECK(c == 8, "8 tasks done");
    fj_pool_shutdown(&p);
    PASS();
}

/* ---- Scaling Models ---- */

static void test_sc_pt(void)
{
    TEST("scaling_point_t");
    scaling_point_t pt = ag_compute_point(0.90, 8);
    CHECK(pt.num_procs == 8, "P=8");
    CHECK(pt.amdahl_speedup > 1.0, "S>1");
    CHECK(pt.gustafson_speedup > pt.amdahl_speedup, "G>=A");
    CHECK(pt.efficiency > 0.0 && pt.efficiency <= 1.0, "eff in (0,1]");
    PASS();
}

static void test_sc_curve(void)
{
    TEST("scaling_curve_t");
    scaling_curve_t c;
    ag_build_curve(&c, 0.95, 32, "test");
    CHECK(c.num_points == 32, "32 pts");
    CHECK(c.points[0].num_procs == 1, "P1");
    CHECK(c.points[31].num_procs == 32, "P32");
    PASS();
}

static void test_dimin(void)
{
    TEST("diminishing returns");
    scaling_curve_t c;
    ag_build_curve(&c, 0.99, 64, "t");
    int dr = ag_diminishing_returns(&c);
    CHECK(dr >= 1 && dr <= 64, "valid range");
    PASS();
}

static void test_load_bal(void)
{
    TEST("load balance");
    double t[] = {1.0, 1.2, 0.9, 1.1};
    load_balance_t lb = ag_analyse_load(t, 4);
    CHECK(lb.min_time == 0.9, "min=0.9");
    CHECK(lb.max_time == 1.2, "max=1.2");
    CHECK(lb.wasted_fraction < 0.3, "wasted<30%");
    PASS();
}

static void test_soh(void)
{
    TEST("speedup w/ overhead");
    double s = ag_speedup_with_overhead(0.9, 16, 0.001);
    CHECK(s > 1.0 && s < 16.0, "valid range");
    PASS();
}

static void test_isoeff(void)
{
    TEST("isoefficiency");
    double w = ag_isoefficiency(0.9, 16, 100.0, 1.0);
    CHECK(w > 0.0, "positive");
    PASS();
}

static void test_pred_rt(void)
{
    TEST("predict runtime");
    double t = ag_predict_runtime(10.0, 90.0, 8, 0.5);
    CHECK(t > 0.0 && t < 110.0, "plausible");
    PASS();
}

static void test_0proc(void)
{
    TEST("zero processors handled");
    CHECK(amdahl_speedup(0.9, 0) == 0.0, "Amdahl 0");
    scaling_point_t pt = ag_compute_point(0.9, 0);
    CHECK(pt.amdahl_speedup == 0.0, "pt 0");
    PASS();
}

/* ---- Lock-Free Primitives ---- */

static void test_cas32(void)
{
    TEST("CAS int32 success");
    int32_t v = 5;
    CHECK(lf_cas_int32(&v, 5, 10), "cas ok");
    CHECK(v == 10, "v=10");
    PASS();
}

static void test_cas32f(void)
{
    TEST("CAS int32 fail");
    int32_t v = 5;
    CHECK(!lf_cas_int32(&v, 99, 10), "cas fail");
    CHECK(v == 5, "unchanged");
    PASS();
}

static void test_faa(void)
{
    TEST("fetch_and_add");
    int32_t v = 10;
    CHECK(lf_fetch_add_int32(&v, 5) == 10, "old=10");
    CHECK(v == 15, "v=15");
    PASS();
}

static void test_casptr(void)
{
    TEST("CAS pointer");
    int a = 1, b = 2;
    void *volatile p = &a;
    CHECK(lf_cas_ptr(&p, &a, &b), "cas ptr ok");
    CHECK(p == &b, "p=&b");
    PASS();
}

static void test_hp(void)
{
    TEST("hazard pointers");
    hp_domain_t dom;
    int obj = 42;
    void *volatile ptr = &obj;
    hp_domain_init(&dom, 2);
    void *p = hp_protect(&dom, 0, 0, &ptr);
    CHECK(p == &obj, "protect ok");
    CHECK(dom.hps[0][0].ptr == &obj, "hp holds ptr");
    hp_clear(&dom, 0, 0);
    CHECK(dom.hps[0][0].ptr == NULL, "hp cleared");
    PASS();
}

static void test_rcu(void)
{
    TEST("RCU lifecycle");
    rcu_domain_t rcu;
    rcu_init(&rcu);
    rcu_read_lock(&rcu);
    rcu_read_unlock(&rcu);
    rcu_synchronize(&rcu);
    PASS();
}

/* ---- Lock-Free Data Structures ---- */

static void test_lfq(void)
{
    TEST("Michael-Scott queue");
    lf_queue_t q; lfq_init(&q);
    int a = 10, b = 20, c = 30;
    lfq_enqueue(&q, &a); lfq_enqueue(&q, &b); lfq_enqueue(&q, &c);
    CHECK(*(int*)lfq_dequeue(&q) == 10, "deq 10");
    CHECK(*(int*)lfq_dequeue(&q) == 20, "deq 20");
    CHECK(*(int*)lfq_dequeue(&q) == 30, "deq 30");
    CHECK(lfq_dequeue(&q) == NULL, "empty->NULL");
    lfq_destroy(&q);
    PASS();
}

static void test_lfs(void)
{
    TEST("Treiber stack");
    lf_stack_t s; lfs_init(&s);
    int a = 100, b = 200;
    lfs_push(&s, &a); lfs_push(&s, &b);
    CHECK(*(int*)lfs_pop(&s) == 200, "pop 200");
    CHECK(*(int*)lfs_pop(&s) == 100, "pop 100");
    CHECK(lfs_pop(&s) == NULL, "empty->NULL");
    lfs_destroy(&s);
    PASS();
}

static void test_lfsa(void)
{
    TEST("ABA-safe stack");
    lf_stack_aba_t s; lfsa_init(&s);
    int x = 1, y = 2, z = 3;
    lfsa_push(&s, &x); lfsa_push(&s, &y); lfsa_push(&s, &z);
    CHECK(*(int*)lfsa_pop(&s) == 3, "pop 3");
    CHECK(*(int*)lfsa_pop(&s) == 2, "pop 2");
    CHECK(*(int*)lfsa_pop(&s) == 1, "pop 1");
    lfsa_destroy(&s);
    PASS();
}

static void test_aba(void)
{
    TEST("ABA demo");
    CHECK(lf_demo_aba(100) == 1, "detected");
    PASS();
}

static void test_prog(void)
{
    TEST("progress class");
    CHECK(lf_progress_classify(0) == LF_WAIT_FREE, "WF");
    CHECK(lf_progress_classify(5) == LF_LOCK_FREE, "LF");
    CHECK(lf_progress_classify(100) == LF_OBSTRUCTION_FREE, "OF");
    PASS();
}

/* ---- Barriers ---- */

static void test_cb1(void)
{
    TEST("Central barrier single");
    central_barrier_t bar;
    central_barrier_init(&bar, 1);
    central_barrier_wait(&bar);
    central_barrier_wait(&bar);
    central_barrier_destroy(&bar);
    PASS();
}

static void *cbw(void *arg)
{
    central_barrier_wait((central_barrier_t *)arg);
    return NULL;
}

static void test_cb4(void)
{
    TEST("Central barrier 4 threads");
    central_barrier_t bar;
    pthread_t th[4];
    central_barrier_init(&bar, 4);
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cbw, &bar);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    central_barrier_destroy(&bar);
    PASS();
}

static void test_tree_init(void)
{
    TEST("Tree barrier construction");
    tree_barrier_t bar;
    tree_barrier_init(&bar, 8, 2);
    CHECK(bar.num_threads == 8, "8 threads");
    CHECK(bar.num_nodes >= 8, ">=8 nodes");
    PASS();
}

static void test_dis_init(void)
{
    TEST("Dissemination barrier construction");
    dissemination_barrier_t bar;
    dis_barrier_init(&bar, 8);
    CHECK(bar.num_threads == 8, "8 threads");
    PASS();
}

static void test_blm(void)
{
    TEST("Barrier latency model");
    double lc = barrier_latency_model(16, BARRIER_CENTRALIZED);
    double lt = barrier_latency_model(16, BARRIER_TREE);
    double ld = barrier_latency_model(16, BARRIER_DISSEMINATION);
    CHECK(lc > 0.0 && lt > 0.0 && ld > 0.0, "all positive");
    CHECK(lt < lc, "tree < central");
    PASS();
}

static void test_bc(void)
{
    TEST("Barrier contention model");
    double cc = barrier_contention_estimate(64, BARRIER_CENTRALIZED);
    double ct = barrier_contention_estimate(64, BARRIER_TREE);
    CHECK(cc > ct, "central more contended");
    PASS();
}

/* ---- Coherence & Memory Model ---- */

static void test_mesi(void)
{
    TEST("MESI transitions");
    mesi_state_t nx;
    CHECK(mesi_transition(MESI_INVALID, 'R', &nx) == 0 && nx == MESI_EXCLUSIVE, "I+R->E");
    CHECK(mesi_transition(MESI_INVALID, 'W', &nx) == 0 && nx == MESI_MODIFIED, "I+W->M");
    CHECK(mesi_transition(MESI_EXCLUSIVE, 'r', &nx) == 0 && nx == MESI_SHARED, "E+r->S");
    CHECK(mesi_transition(MESI_EXCLUSIVE, 'w', &nx) == 0 && nx == MESI_INVALID, "E+w->I");
    CHECK(mesi_transition(MESI_MODIFIED, 'E', &nx) == 0 && nx == MESI_INVALID, "M+E->I");
    CHECK(mesi_transition(MESI_SHARED, 'X', &nx) == -1, "bad event");
    PASS();
}

static void test_mesi_st(void)
{
    TEST("MESI stable");
    CHECK(mesi_is_stable(MESI_INVALID), "I stable");
    CHECK(mesi_is_stable(MESI_SHARED), "S stable");
    CHECK(mesi_is_stable(MESI_EXCLUSIVE), "E stable");
    CHECK(!mesi_is_stable(MESI_MODIFIED), "M not stable");
    PASS();
}

static void test_fs(void)
{
    TEST("False sharing detect");
    /* struct fields guaranteed adjacent in memory */
    struct { int v1; int v2; } pair = {0, 0};
    CHECK(false_sharing_detect(&pair.v1, &pair.v2) == 1, "struct fields = same line");
    PASS();
}

static void test_clp(void)
{
    TEST("Cache line pad");
    int pad = cache_line_pad_size(sizeof(int));
    CHECK(pad >= 60 && pad <= 64, "pad 60-64");
    PASS();
}

static void test_numa(void)
{
    TEST("NUMA topology");
    numa_topology_t t;
    CHECK(numa_get_topology(&t) == 0, "topo ok");
    CHECK(t.num_nodes >= 1, ">=1 node");
    PASS();
}

static void test_ft(void)
{
    TEST("First touch policy");
    int tfp[4] = {0,0,1,1};
    int tn[2] = {0,1};
    int hn[4];
    CHECK(numa_first_touch_policy(4, tfp, tn, 2, hn) == 0, "ok");
    CHECK(hn[0] == 0 && hn[2] == 1, "correct nodes");
    PASS();
}

static void test_rar(void)
{
    TEST("Remote access ratio");
    int hn[4] = {0,0,1,1};
    int at[4] = {0,1,1,0};
    int tn[2] = {0,1};
    double r = numa_remote_access_ratio(4, hn, at, tn, 2);
    CHECK(fabs(r - 0.5) < 0.01, "2/4 = 0.5");
    PASS();
}

static void test_mc(void)
{
    TEST("Memory consistency models");
    CHECK(!mem_order_is_reordered(MC_SEQUENTIAL_CONSISTENCY, "WR"), "SC no WR");
    CHECK(mem_order_is_reordered(MC_TOTAL_STORE_ORDER, "WR"), "TSO WR ok");
    CHECK(!mem_order_is_reordered(MC_TOTAL_STORE_ORDER, "WW"), "TSO no WW");
    CHECK(mem_order_is_reordered(MC_RELAXED_MEMORY_ORDER, "WR"), "RMO WR ok");
    CHECK(mem_order_is_reordered(MC_RELAXED_MEMORY_ORDER, "WW"), "RMO WW ok");
    CHECK(mem_order_fence_cost(MC_TOTAL_STORE_ORDER) >= 0, "fence cost");
    PASS();
}

static void test_sb(void)
{
    TEST("Store buffer simulation");
    char ops[] = {'S','S','L','F','L'};
    int vals[] = {10,20,0,0,0};
    int vis[5];
    store_buffer_model(ops, vals, 5, vis, 5);
    CHECK(vis[0] == 10, "S10->10");
    CHECK(vis[1] == 20, "S20->20");
    CHECK(vis[2] == 20, "load sees buffer");
    CHECK(vis[3] == 20, "fence drains");
    CHECK(vis[4] == 20, "post-fence load");
    PASS();
}

/* ---- Roofline ---- */

static void test_rl_ai(void)
{
    TEST("Roofline AI");
    CHECK(fabs(roofline_arithmetic_intensity(100.0, 50.0) - 2.0) < 0.001, "100/50=2");
    PASS();
}

static void test_rl_ridge(void)
{
    TEST("Roofline ridge");
    hw_spec_t hw = hw_spec_default();
    CHECK(roofline_ridge_point(hw.peak_gflops, hw.peak_bandwidth_gbs) > 1.0, "ridge>1");
    PASS();
}

static void test_rl_mem(void)
{
    TEST("Roofline memory-bound");
    hw_spec_t hw = hw_spec_default();
    roofline_result_t r = roofline_analyze(&hw, 2.0, 32.0, 8.0);
    CHECK(r.is_compute_bound == 0, "mem-bound");
    CHECK(strcmp(r.bottleneck, "memory-bound") == 0, "bottleneck=m");
    PASS();
}

static void test_rl_comp(void)
{
    TEST("Roofline compute-bound");
    hw_spec_t hw = hw_spec_default();
    roofline_result_t r = roofline_analyze(&hw, 2000.0, 64.0, 16.0);
    CHECK(r.is_compute_bound == 1, "compute-bound");
    CHECK(strcmp(r.bottleneck, "compute-bound") == 0, "bottleneck=c");
    PASS();
}

static void test_stream(void)
{
    TEST("STREAM triad estimate");
    hw_spec_t hw = hw_spec_default();
    double g = estimate_stream_triad(&hw, 10000000);
    CHECK(g > 0.0 && g < hw.peak_gflops, "0 < STREAM < peak");
    PASS();
}

static void test_dgemm(void)
{
    TEST("DGEMM estimate");
    hw_spec_t hw = hw_spec_default();
    double g = estimate_dgemm(&hw, 1024, 1024, 1024);
    CHECK(g > 100.0, "DGEMM > 100 GFLOP/s");
    PASS();
}

static void test_spmv(void)
{
    TEST("SPMV estimate");
    hw_spec_t hw = hw_spec_default();
    double g = estimate_spmv(&hw, 100000, 10000);
    CHECK(g > 0.0 && g < 100.0, "SPMV memory-bound");
    PASS();
}

static void test_stencil(void)
{
    TEST("Stencil 2D estimate");
    hw_spec_t hw = hw_spec_default();
    double gc = estimate_stencil_2d(&hw, 256, 256, 1);
    double gd = estimate_stencil_2d(&hw, 256, 256, 0);
    CHECK(gc >= gd, "cache >= DRAM");
    PASS();
}

static void test_simd(void)
{
    TEST("SIMD tech info");
    double w, f;
    simd_tech_info(TECH_AVX2, &w, &f);
    CHECK(w == 256.0 && f == 16.0, "AVX2 256b/16flop");
    simd_tech_info(TECH_AVX512, &w, &f);
    CHECK(w == 512.0, "AVX-512 512b");
    simd_tech_info(TECH_NEON, &w, &f);
    CHECK(w == 128.0 && f == 4.0, "NEON 128b/4flop");
    PASS();
}

/* ---- Loop Transforms ---- */

static void test_lpf(void)
{
    TEST("Loop fission points");
    loop_nest_t n; memset(&n, 0, sizeof(n));
    n.num_deps = 2;
    n.deps[0].source_iter = 5;
    n.deps[1].source_iter = 10;
    int pts[4];
    CHECK(lp_suggest_fission(&n, pts, 4) == 2, "2 points");
    CHECK(pts[0] == 6 && pts[1] == 11, "correct points");
    PASS();
}

static void test_lpfuse(void)
{
    TEST("Loop fusion check");
    loop_nest_t a, b;
    memset(&a, 0, sizeof(a)); a.bounds[0] = 100;
    memset(&b, 0, sizeof(b)); b.bounds[0] = 100;
    CHECK(lp_can_fuse(&a, &b), "same bounds fuse");
    b.bounds[0] = 50;
    CHECK(!lp_can_fuse(&a, &b), "diff bounds no fuse");
    PASS();
}

static void test_lpi(void)
{
    TEST("Loop interchange");
    loop_nest_t o, i;
    memset(&o, 0, sizeof(o)); o.bounds[0] = 100;
    memset(&i, 0, sizeof(i)); i.bounds[0] = 200;
    int sb, sa;
    CHECK(lp_should_interchange(&o, &i, &sb, &sa) == 1, "beneficial");
    CHECK(sb == 200 && sa == 1, "stride 200->1");
    PASS();
}

/* ---- Main ---- */

int main(void)
{
    printf("\n  mini-parallel-compute Test Suite\n");
    printf("  ================================\n\n");

    printf("Data & Task Parallelism:\n");
    test_dp_map(); test_dp_reduce(); test_dp_scan_ex();
    test_dp_scan_in(); test_dp_chunks();
    test_amdahl(); test_gustafson(); test_task_graph(); test_pipeline();

    printf("\nFork-Join:\n");
    test_deque_ops(); test_deque_steal(); test_fj_direct(); test_pool();

    printf("\nScaling Models:\n");
    test_sc_pt(); test_sc_curve(); test_dimin(); test_load_bal();
    test_soh(); test_isoeff(); test_pred_rt(); test_0proc();

    printf("\nLock-Free Primitives:\n");
    test_cas32(); test_cas32f(); test_faa(); test_casptr();
    test_hp(); test_rcu();

    printf("\nLock-Free DS:\n");
    test_lfq(); test_lfs(); test_lfsa(); test_aba(); test_prog();

    printf("\nBarriers:\n");
    test_cb1(); test_cb4(); test_tree_init(); test_dis_init();
    test_blm(); test_bc();

    printf("\nCoherence & Memory:\n");
    test_mesi(); test_mesi_st(); test_fs(); test_clp();
    test_numa(); test_ft(); test_rar(); test_mc(); test_sb();

    printf("\nRoofline:\n");
    test_rl_ai(); test_rl_ridge(); test_rl_mem(); test_rl_comp();
    test_stream(); test_dgemm(); test_spmv(); test_stencil(); test_simd();

    printf("\nLoop Transforms:\n");
    test_lpf(); test_lpfuse(); test_lpi();

    printf("\n  ================================\n");
    printf("  %d passed, %d failed\n\n", tests_passed, tests_failed);
    return tests_failed > 0 ? 1 : 0;
}
