#ifndef OMP_CORE_H
#define OMP_CORE_H

/**
 * omp_core.h — L1 Definitions: Core OpenMP Runtime Structures
 *
 * L1: struct/typedef/enum for work items, thread pool, barrier phases
 * L2: Core Concepts — Fork-Join, Work-Stealing, Barrier Synchronization
 * L3: Engineering Structures — Lock-free work queue, sense-reversing barrier
 * L4: Standards — Amdahl's Law, Gustafson's Law, Memory Consistency Model
 *
 * MIT 6.004 / Berkeley CS 267 / CMU 15-418 alignment
 */

#include <stddef.h>
#include <stdint.h>

/* ============================================================
 * L1: Core Type Definitions
 * ============================================================ */

/** Work item granularity classification (Amdahl fraction estimation) */
typedef enum {
    WORK_FINE   = 0,   /* < 1μs per item — overhead dominates       */
    WORK_MEDIUM = 1,   /* 1μs–100μs — balanced                     */
    WORK_COARSE = 2    /* > 100μs — parallelization efficient       */
} work_granularity_t;

/** Scheduling policy (L3: engineering structure of work distribution) */
typedef enum {
    SCHED_STATIC  = 0,  /* Round-robin chunk assignment             */
    SCHED_DYNAMIC = 1,  /* Thread claims next available chunk       */
    SCHED_GUIDED  = 2,  /* Decreasing chunk size                   */
    SCHED_WORK_STEAL = 3 /* Work-stealing (Cilk-style)              */
} sched_policy_t;

/** Barrier type taxonomy (L2: synchronization concept) */
typedef enum {
    BARRIER_CENTRAL   = 0,  /* Centralized counter-based            */
    BARRIER_TREE      = 1,  /* Combining tree O(log P)             */
    BARRIER_SENSE_REV = 2,  /* Sense-reversing O(1) per thread      */
    BARRIER_DISSEM    = 3   /* Dissemination barrier O(log P)       */
} barrier_type_t;

/** A unit of parallel work (L1: fundamental data structure) */
typedef struct {
    void    *data;          /* Input data pointer                   */
    void    *result;        /* Output buffer                        */
    size_t   start;         /* Range start index                    */
    size_t   end;           /* Range end index (exclusive)          */
    int      id;            /* Logical work item ID                */
    work_granularity_t grain; /* Granularity hint                   */
} work_item_t;

/** Thread pool statistics (L4: Amdahl's Law instrumentation) */
typedef struct {
    double   parallel_time;    /* T_parallel (measured)             */
    double   serial_time;      /* T_serial = sequential portion     */
    double   overhead_time;    /* Synchronization + scheduling      */
    double   speedup;          /* S = T_serial / T_parallel         */
    double   efficiency;       /* E = S / P                        */
    double   amdahl_serial_f;  /* f = serial fraction (derived)     */
    uint64_t work_items_done;
    uint64_t steals_attempted;
    uint64_t steals_successful;
    int      num_threads;
} pool_stats_t;

/* ============================================================
 * L2: Core API — Fork-Join Model
 * ============================================================ */

/**
 * Compute Amdahl's Law speedup:
 *   S(p) = 1 / (f + (1-f)/p)
 * where f = serial fraction, p = number of processors.
 * Reference: Amdahl, G.M. "Validity of the single processor
 *   approach to achieving large scale computing capabilities"
 *   AFIPS Spring Joint Computer Conference, 1967.
 */
double omp_amdahl_speedup(double serial_fraction, int num_procs);

/**
 * Compute Gustafson's Law speedup (scaled speedup):
 *   S(p) = p + (1-p)*f
 * where f is the serial fraction of the parallel execution.
 * Reference: Gustafson, J.L. "Reevaluating Amdahl's Law"
 *   Communications of the ACM, 1988.
 */
double omp_gustafson_speedup(double serial_fraction, int num_procs);

/**
 * Estimate optimal chunk size for static scheduling,
 * minimizing load imbalance given work variance σ².
 * Kruskal-Weiss model: optimal K ≈ σ·√(N/P³)
 */
size_t omp_optimal_chunk_size(size_t total_items, int num_threads,
                               double work_variance);

/** Initialize thread pool monitoring */
void omp_pool_stats_init(pool_stats_t *stats);

/** Compute derived statistics (speedup, efficiency, Amdahl fraction) */
void omp_pool_stats_compute(pool_stats_t *stats, double serial_baseline);

#endif /* OMP_CORE_H */

/* ============================================================
 * L6: Canonical Problems — Benchmark & Diagnostic Tools
 * ============================================================ */

/** Benchmark centralized vs. sense-reversing barrier */
void omp_barrier_benchmark(int num_threads, int rounds,
                            double *time_central, double *time_sense);

/** Measure speedup for configurable serial fraction (L4 validation) */
void omp_speedup_measure(double serial_fraction, int total_work,
                          int num_threads, pool_stats_t *stats);

/** Full OpenMP runtime introspection report */
void omp_environment_report(void);

/** Analyze static work distribution and load imbalance */
void omp_work_distribution_analysis(int n_items, int chunk_size, int nthreads);
