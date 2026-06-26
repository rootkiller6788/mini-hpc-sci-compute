#ifndef OMP_MEMORY_H
#define OMP_MEMORY_H

/**
 * omp_memory.h — L3/L8: Memory Management for Parallel Systems
 *
 * L3: NUMA-aware allocation, first-touch policy, page migration
 * L8: Cache-oblivious algorithms, false-sharing prevention, memory bandwidth
 *
 * MIT 6.172 / ETH 263-3501 / CMU 15-418 alignment
 */

#include <stddef.h>
#include <stdint.h>

/* ============================================================
 * L3: NUMA-Aware Memory Allocation
 * ============================================================ */

/**
 * NUMA node topology descriptor.
 * Inferred from OpenMP place information.
 */
typedef struct {
    int  num_nodes;         /* Number of NUMA nodes detected */
    int  num_cpus;          /* Total CPU count */
    int *cpu_to_node;       /* Mapping: cpu_id → numa_node */
    int *node_cpu_count;    /* CPUs per NUMA node */
} omp_numa_topology_t;

/**
 * Detect NUMA topology from OpenMP runtime.
 * Uses omp_get_num_places() and omp_get_place_num_procs().
 * Returns 0 on success, -1 if topology unavailable.
 */
int omp_detect_numa_topology(omp_numa_topology_t *topo);

/** Free NUMA topology resources */
void omp_numa_topology_destroy(omp_numa_topology_t *topo);

/**
 * First-touch allocation: allocate and initialize memory from the
 * thread that will primarily use it. This ensures pages are placed
 * on the local NUMA node (critical for bandwidth-bound workloads).
 *
 * Size is allocated with aligned_alloc(64), then parallel-initialized
 * so each thread touches its own partition.
 */
void *omp_numa_first_touch_alloc(size_t total_bytes, int num_threads);

/**
 * Parallel memory bandwidth measurement (STREAM triad benchmark subset).
 * a[i] = b[i] + scalar * c[i]
 * Reports achieved GB/s per NUMA domain configuration.
 * Reference: McCalpin, J.D. "Memory Bandwidth and Machine Balance
 *   in Current High Performance Computers" IEEE TCCA, 1995.
 */
double omp_stream_triad_bench(double *a, const double *b, const double *c,
                               int n, double scalar, int num_threads);

/* ============================================================
 * L8: Cache Performance and False Sharing
 * ============================================================ */

/**
 * Cache line size detection (portable approximation).
 * Uses omp_get_proc_bind() info and common sizes (64B on x86, 128B on ARM).
 * Returns conservative estimate: 64 bytes.
 */
int omp_cache_line_size(void);

/**
 * Demonstrate false sharing: two threads increment adjacent counters.
 * Case 1: counters in same cache line → performance degradation.
 * Case 2: counters padded to different cache lines → normal scaling.
 * Returns: {time_with_falsesharing, time_without_falsesharing, ratio}.
 */
void omp_false_sharing_demo(int iterations, int num_threads,
                             double *time_false, double *time_padded,
                             double *ratio);

/**
 * Allocate cache-line padded memory to avoid false sharing.
 * Each element is padded to a full cache line boundary.
 * total_elements × cache_line_size bytes allocated.
 */
void *omp_cache_padded_alloc(size_t element_size, int num_elements,
                               int cache_line_bytes);

/* ============================================================
 * L8: Cache-Oblivious Algorithms
 * ============================================================ */

/**
 * Cache-oblivious matrix transpose (recursive block decomposition).
 * Recursively subdivides matrix into 4 quadrants until block fits in cache.
 * Optimal O(mn/B) cache misses without tuning parameters.
 * Reference: Frigo, M. et al. "Cache-Oblivious Algorithms"
 *   ACM Transactions on Algorithms, 2012.
 */
void omp_cache_oblivious_transpose(double *A, int rows, int cols);

/**
 * Cache-oblivious parallel matrix multiply (recursive).
 * Recursively splits into 8 sub-multiplications (Strassen-like partitioning).
 * Uses OpenMP tasks for parallelism at top levels, sequential at leaf.
 */
void omp_cache_oblivious_matmul(const double *A, const double *B, double *C,
                                 int n, int cutoff);

#endif /* OMP_MEMORY_H */

/* ============================================================
 * Self-Test
 * ============================================================ */
int omp_memory_self_test(void);
