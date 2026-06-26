#ifndef OMP_PATTERNS_H
#define OMP_PATTERNS_H

/**
 * omp_patterns.h — L3 Engineering Structures: Parallel Design Patterns
 *
 * L3: Master-Worker, Map-Reduce, Pipeline, Fork-Join, Divide-Conquer
 * L6: Canonical Problems — Word Count (MapReduce), Image Pipeline, Tree Traversal
 * L8: Advanced — Work-Stealing Scheduler, Lock-Free SPSC Queue
 *
 * Berkeley CS 267 / CMU 15-418 / MIT 6.172 alignment
 */

#include <stddef.h>
#include <stdint.h>

/* ============================================================
 * L3: Map-Reduce Pattern
 * ============================================================ */

/**
 * Map-Reduce over integer array.
 * map_fn: applied to each element (embarrassingly parallel).
 * reduce_fn: combines partial results using OpenMP reduction tree.
 *
 * Reference: Dean, J. and Ghemawat, S. "MapReduce: Simplified
 *   Data Processing on Large Clusters" OSDI 2004.
 */
typedef int (*map_int_fn)(int value);
typedef int (*reduce_int_fn)(int a, int b);

int omp_mapreduce_int(const int *data, int n,
                       map_int_fn mapper, reduce_int_fn reducer,
                       int identity);

/**
 * Map-Reduce over double array with configurable map/reduce.
 * Identity element depends on reduction operation (e.g., 0 for +, 1 for *).
 */
double omp_mapreduce_double(const double *data, int n,
                             double (*mapper)(double),
                             double (*reducer)(double, double),
                             double identity);

/* ============================================================
 * L3: Master-Worker Pattern (Work Queue)
 * ============================================================ */

/**
 * Work item with payload, processed by worker threads.
 * Master enqueues work; workers dequeue and process.
 */
typedef struct {
    void  *payload;
    size_t payload_size;
    int    work_id;
    int    priority;   /* 0 = highest, >0 = lower priority */
} omp_work_item_t;

/** Work queue bounded by max_items. Thread-safe push/pop using critical. */
typedef struct {
    omp_work_item_t *items;
    volatile int     head;       /* Next item to dequeue */
    volatile int     tail;       /* Next slot to enqueue */
    volatile int     count;      /* Current item count */
    int              capacity;
} omp_work_queue_t;

/** Initialize bounded work queue */
void omp_work_queue_init(omp_work_queue_t *q, int capacity);

/** Enqueue work item (blocks if full via spin-wait). Returns 0 on success, -1 if full. */
int omp_work_queue_push(omp_work_queue_t *q, omp_work_item_t item);

/** Dequeue work item (returns 0 on success, -1 if empty). */
int omp_work_queue_pop(omp_work_queue_t *q, omp_work_item_t *item);

/** Free work queue resources */
void omp_work_queue_destroy(omp_work_queue_t *q);

/* ============================================================
 * L3: Pipeline Pattern
 * ============================================================ */

/**
 * Pipeline stage descriptor.
 * Each stage has a processing function and optional input/output buffers.
 * Stages connected via depend(inout:) on token data.
 */
typedef void (*pipeline_stage_fn)(void *token, int stage_id);

/**
 * Execute a linear pipeline of `num_stages` stages on `num_tokens` items.
 * Uses OpenMP task dependencies to enforce stage ordering.
 * Each token flows through all stages sequentially but tokens run in parallel.
 */
void omp_pipeline_execute(pipeline_stage_fn *stages, int num_stages,
                           void **tokens, int num_tokens,
                           size_t token_size);

/* ============================================================
 * L3: Divide-and-Conquer + Work Stealing (L8)
 * ============================================================ */

/**
 * Recursive parallel binary-tree reduction.
 * Splits array [l, r) recursively, creating OpenMP tasks.
 * Uses cutoff to avoid task-overhead for small subproblems.
 * This demonstrates Cilk-style work-stealing via OpenMP untied tasks.
 *
 * Reference: Blumofe, R.D. and Leiserson, C.E.
 *   "Scheduling Multithreaded Computations by Work Stealing"
 *   JACM, 1999.
 */
double omp_divide_conquer_reduce(const double *arr, int l, int r, int cutoff);

/**
 * Parallel tree traversal sum using OpenMP tasks.
 * Demonstrates recursive parallelism on irregular data structures.
 * Each node processed as independent task; internal nodes wait on children.
 */
typedef struct omp_tree_node {
    double              value;
    struct omp_tree_node *left;
    struct omp_tree_node *right;
} omp_tree_node_t;

double omp_parallel_tree_sum(const omp_tree_node_t *root, int cutoff);

/* ============================================================
 * L6: Canonical Problem — Parallel Word Count (Map-Reduce)
 * ============================================================ */

/**
 * Parallel word frequency counter.
 * Splits text into chunks, each thread counts locally,
 * then merges into global hash map using critical sections.
 * Returns total word count.
 */
int omp_parallel_word_count(const char *text, int text_len,
                             int *unique_words_out);

/**
 * Parallel string search (grep pattern).
 * Returns number of occurrences of 'pattern' in 'text'.
 * Uses parallel for with private counters + critical merge.
 */
int omp_parallel_string_search(const char *text, int text_len,
                                 const char *pattern);

#endif /* OMP_PATTERNS_H */

/* ============================================================
 * Self-Test
 * ============================================================ */
int omp_patterns_self_test(void);
