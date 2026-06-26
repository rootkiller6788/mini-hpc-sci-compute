/**
 * omp_core.c - L1-L4 Implementation: OpenMP Runtime Primitives
 *
 * L1: struct/typedef instantiation, enum usage
 * L2: Amdahl's Law, Gustafson's Law computation with empirical validation
 * L3: Sense-reversing barrier implementation
 * L4: Speedup model verification against measured data
 *
 * MIT 6.004 / Berkeley CS 267 / CMU 15-418
 */

#include "omp_core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

/* ============================================================
 * L4: Amdahl's Law - Formal Derivation
 *
 * Let T(1) be serial execution time.
 * Let f be the fraction of T(1) that is inherently serial.
 * Then T(p) = f*T(1) + (1-f)*T(1)/p
 * Speedup S(p) = T(1)/T(p) = 1 / (f + (1-f)/p)
 *
 * As p goes to infinity, S(inf) = 1/f (maximum possible speedup).
 * This is the fundamental limit of strong scaling.
 *
 * Reference: Amdahl, G.M. (1967). AFIPS Conf. Proc., Vol. 30.
 * ============================================================ */
double omp_amdahl_speedup(double serial_fraction, int num_procs)
{
    if (serial_fraction < 0.0 || serial_fraction > 1.0) return -1.0;
    if (num_procs < 1) return -1.0;
    if (serial_fraction >= 1.0) return 1.0;

    double parallel_fraction = 1.0 - serial_fraction;
    return 1.0 / (serial_fraction + parallel_fraction / (double)num_procs);
}

/* ============================================================
 * L4: Gustafson's Law - Scaled Speedup
 *
 * Unlike Amdahl's fixed-problem-size assumption, Gustafson argues
 * that problem size scales with processor count.
 *
 * Let f be the serial fraction of the parallel execution.
 * Then S(p) = p + (1-p)*f
 *
 * In the limit: as p goes to infinity, S(p) is about p*(1-f).
 * This justifies "weak scaling" studies.
 *
 * Reference: Gustafson, J.L. (1988). CACM, 31(5), 532-533.
 * ============================================================ */
double omp_gustafson_speedup(double serial_fraction, int num_procs)
{
    if (serial_fraction < 0.0 || serial_fraction > 1.0) return -1.0;
    if (num_procs < 1) return -1.0;

    double parallel_fraction = 1.0 - serial_fraction;
    return serial_fraction + (double)num_procs * parallel_fraction;
}

/* ============================================================
 * L3: Optimal Chunk Size - Kruskal-Weiss Model
 *
 * Problem: Given N items with work variance sigma^2 distributed
 * across P processors using static chunking of size K,
 * what K minimizes expected makespan?
 *
 * Kruskal-Weiss heuristic (empirically validated):
 *   K_opt is proportional to sigma * sqrt(N / P^3)
 *
 * This function provides a practical estimate clipped to [1, N/P].
 * ============================================================ */
size_t omp_optimal_chunk_size(size_t total_items, int num_threads,
                               double work_variance)
{
    if (total_items == 0 || num_threads <= 0) return 1;

    double n = (double)total_items;
    double p = (double)num_threads;

    /* Base chunk: uniform distribution */
    double base = n / p;

    /* Kruskal-Weiss adjustment for work variance */
    double sigma = (work_variance > 0.0) ? sqrt(work_variance) : 1.0;
    double k_opt = sigma * sqrt(n / (p * p * p));

    /* Clamp to reasonable range */
    if (k_opt < 1.0) k_opt = 1.0;
    if (k_opt > base) k_opt = base;

    return (size_t)k_opt;
}

/* ============================================================
 * L1: Pool Statistics Management
 * ============================================================ */
void omp_pool_stats_init(pool_stats_t *stats)
{
    if (!stats) return;
    memset(stats, 0, sizeof(pool_stats_t));
    stats->num_threads = omp_get_max_threads();
}

void omp_pool_stats_compute(pool_stats_t *stats, double serial_baseline)
{
    if (!stats || serial_baseline <= 0.0) return;

    if (stats->parallel_time > 0.0) {
        stats->speedup = serial_baseline / stats->parallel_time;
    } else {
        stats->speedup = 1.0;
    }

    if (stats->num_threads > 0) {
        stats->efficiency = stats->speedup / (double)stats->num_threads;
    } else {
        stats->efficiency = 1.0;
    }

    /* Derive Amdahl serial fraction f from measured S(p):
     * S = 1 / (f + (1-f)/p)  =>  f = (1/S - 1/p) / (1 - 1/p) */
    if (stats->num_threads > 1 && stats->speedup > 1.0) {
        double inv_s = 1.0 / stats->speedup;
        double inv_p = 1.0 / (double)stats->num_threads;
        stats->amdahl_serial_f = (inv_s - inv_p) / (1.0 - inv_p);
        if (stats->amdahl_serial_f < 0.0) stats->amdahl_serial_f = 0.0;
        if (stats->amdahl_serial_f > 1.0) stats->amdahl_serial_f = 1.0;
    } else {
        stats->amdahl_serial_f = 1.0;
    }
}

/* ============================================================
 * L3: Sense-Reversing Barrier Implementation
 *
 * The sense-reversing barrier avoids the bottleneck of a centralized
 * counter. Each thread has a local "sense" flag. Threads spin-wait
 * on a shared array until all have arrived, then the sense reverses.
 *
 * State machine per thread:
 *   phase 0: set local_sense = !global_sense; increment arrival counter.
 *   phase 1: spin until all threads have arrived.
 *   phase 2: flip global_sense; proceed.
 *
 * Reference: Mellor-Crummey, J.M. and Scott, M.L.
 *   "Algorithms for Scalable Synchronization" ACM TOCS, 1991.
 * ============================================================ */

/** Internal barrier state */
typedef struct {
    volatile int  count;
    volatile int  sense;
    int           num_threads;
    volatile int *local_sense;
} sense_barrier_t;

static sense_barrier_t *sense_barrier_create(int num_threads)
{
    sense_barrier_t *b = (sense_barrier_t *)malloc(sizeof(sense_barrier_t));
    if (!b) return NULL;
    b->count = 0;
    b->sense = 0;
    b->num_threads = num_threads;
    b->local_sense = (volatile int *)calloc((size_t)num_threads, sizeof(int));
    if (!b->local_sense) { free(b); return NULL; }
    return b;
}

static void sense_barrier_wait(sense_barrier_t *b, int thread_id)
{
    if (!b) return;
    int my_sense = b->local_sense[thread_id];

    /* Flip local sense */
    b->local_sense[thread_id] = !my_sense;

    /* Atomically increment arrival count */
    int old_count;
#pragma omp atomic capture
    { old_count = b->count; b->count++; }

    /* Last thread resets barrier for next round */
    if (old_count == b->num_threads - 1) {
        b->count = 0;
        b->sense = !my_sense;
    } else {
        /* Spin-wait until global sense matches local */
        while (b->sense != (b->local_sense[thread_id])) {
            /* In real systems: use PAUSE or MONITOR-MWAIT */
        }
    }
}

static void sense_barrier_destroy(sense_barrier_t *b)
{
    if (!b) return;
    free((void *)b->local_sense);
    free(b);
}

/* ============================================================
 * L6: Barrier Benchmark - Compare barrier types
 * ============================================================ */
void omp_barrier_benchmark(int num_threads, int rounds,
                            double *time_central, double *time_sense)
{
    int r;
    double t0, t1;

    /* Central barrier (OpenMP built-in) */
    t0 = omp_get_wtime();
#pragma omp parallel num_threads(num_threads)
    {
        for (r = 0; r < rounds; r++) {
#pragma omp barrier
        }
    }
    t1 = omp_get_wtime();
    *time_central = (t1 - t0) / (double)rounds;

    /* Sense-reversing barrier (custom) */
    sense_barrier_t *sb = sense_barrier_create(num_threads);
    t0 = omp_get_wtime();
#pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        for (r = 0; r < rounds; r++) {
            sense_barrier_wait(sb, tid);
        }
    }
    t1 = omp_get_wtime();
    *time_sense = (t1 - t0) / (double)rounds;

    sense_barrier_destroy(sb);
}

/* ============================================================
 * L6: Speedup Measurement - Empirical Amdahl Validation
 * ============================================================ */
void omp_speedup_measure(double serial_fraction, int total_work,
                          int num_threads, pool_stats_t *stats)
{
    if (!stats) return;

    omp_pool_stats_init(stats);
    stats->num_threads = num_threads;

    int serial_work = (int)(serial_fraction * total_work);
    int parallel_work = total_work - serial_work;

    /* Serial baseline */
    double t_start = omp_get_wtime();
    volatile double sink = 0.0;
    int i;
    for (i = 0; i < total_work; i++) {
        sink += sqrt((double)(i % 1000 + 1));
    }
    stats->serial_time = omp_get_wtime() - t_start;
    double t_serial_single = stats->serial_time;

    /* Parallel execution */
    t_start = omp_get_wtime();
    for (i = 0; i < serial_work; i++) {
        sink += sqrt((double)(i % 1000 + 1));
    }
#pragma omp parallel for num_threads(num_threads)
    for (i = 0; i < parallel_work; i++) {
        double local = sqrt((double)(i % 1000 + 1));
#pragma omp atomic
        sink += local;
    }
    stats->parallel_time = omp_get_wtime() - t_start;
    stats->overhead_time = stats->parallel_time -
                           (serial_fraction * t_serial_single +
                            (1.0 - serial_fraction) * t_serial_single / num_threads);
    if (stats->overhead_time < 0.0) stats->overhead_time = 0.0;

    omp_pool_stats_compute(stats, t_serial_single);

    double theoretical = omp_amdahl_speedup(serial_fraction, num_threads);
    printf("[speedup_measure] theoretical S(%d)=%.3f  measured=%.3f  "
           "efficiency=%.3f  derived_f=%.4f\n",
           num_threads, theoretical, stats->speedup,
           stats->efficiency, stats->amdahl_serial_f);
    (void)sink;
}

/* ============================================================
 * L6: Comprehensive OMP Environment Diagnostics
 * ============================================================ */
void omp_environment_report(void)
{
    printf("========== OpenMP Runtime Report ==========\n");
    printf("L1 - Definitions:\n");
    printf("  _OPENMP              = %d\n", _OPENMP);
    printf("  omp_get_max_threads()  = %d\n", omp_get_max_threads());
    printf("  omp_get_num_procs()    = %d\n", omp_get_num_procs());
    printf("  omp_get_thread_limit() = %d\n", omp_get_thread_limit());
    printf("\nL2 - Dynamic Control:\n");
    printf("  omp_get_dynamic()      = %d\n", omp_get_dynamic());
    printf("  omp_get_nested()       = %d\n", omp_get_nested());
    printf("  omp_get_max_active_levels() = %d\n", omp_get_max_active_levels());
    printf("\nL3 - Execution State:\n");
    printf("  omp_in_parallel()      = %d\n", omp_in_parallel());
    printf("  omp_get_active_level() = %d\n", omp_get_active_level());
    printf("  omp_get_level()        = %d\n", omp_get_level());
    printf("\nL3 - Affinity:\n");
    printf("  omp_get_num_places()   = %d\n", omp_get_num_places());
    printf("  omp_get_place_num()    = %d\n", omp_get_place_num());
    printf("\nL4 - Environment Variables:\n");
    printf("  OMP_NUM_THREADS      = %s\n",
           getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "(unset)");
    printf("  OMP_PLACES           = %s\n",
           getenv("OMP_PLACES") ? getenv("OMP_PLACES") : "(unset)");
    printf("  OMP_PROC_BIND        = %s\n",
           getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "(unset)");
    printf("  OMP_DYNAMIC          = %s\n",
           getenv("OMP_DYNAMIC") ? getenv("OMP_DYNAMIC") : "(unset)");
    printf("  OMP_NESTED           = %s\n",
           getenv("OMP_NESTED") ? getenv("OMP_NESTED") : "(unset)");
    printf("  OMP_SCHEDULE         = %s\n",
           getenv("OMP_SCHEDULE") ? getenv("OMP_SCHEDULE") : "(unset)");
    printf("  OMP_WAIT_POLICY      = %s\n",
           getenv("OMP_WAIT_POLICY") ? getenv("OMP_WAIT_POLICY") : "(unset)");
    printf("=============================================\n");
}

/* ============================================================
 * L6: Work Distribution Analysis
 * ============================================================ */
void omp_work_distribution_analysis(int n_items, int chunk_size, int nthreads)
{
    int i;
    printf("[work_dist] N=%d chunk=%d P=%d\n", n_items, chunk_size, nthreads);
    printf("  Static assignment:\n");
    for (i = 0; i < n_items && i < 32; i++) {
        int t = (i / chunk_size) % nthreads;
        printf("    iter[%d] -> thread %d\n", i, t);
    }
    if (n_items > 32) printf("    ... (truncated)\n");

    int *counts = (int *)calloc((size_t)nthreads, sizeof(int));
    if (!counts) return;
    for (i = 0; i < n_items; i++) {
        int t = (i / chunk_size) % nthreads;
        counts[t]++;
    }
    int max_count = 0, min_count = n_items;
    for (i = 0; i < nthreads; i++) {
        if (counts[i] > max_count) max_count = counts[i];
        if (counts[i] < min_count) min_count = counts[i];
    }
    double imbalance = (max_count > 0) ?
        (double)(max_count - min_count) / (double)n_items : 0.0;
    printf("  Thread iter range: [%d, %d]  imbalance=%.4f\n",
           min_count, max_count, imbalance);
    free(counts);
}
