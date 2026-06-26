#ifndef DATA_TASK_PARALLEL_H
#define DATA_TASK_PARALLEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Data Parallelism ────────────────────────────────────────────────────
 * Split data across processes/threads, each performs the same operation.
 * Example: sum N elements → split into P chunks → each sums its chunk.
 *
 * Classic patterns:
 *   Map:    apply f to each element independently
 *   Reduce: combine elements via associative op (sum, max, ...)
 *   Scan:   prefix sum — each output[i] = reduce(input[0..i])
 *
 * Task Parallelism:
 *   Different operations on same or different data, expressed as a
 *   directed acyclic graph (DAG) of tasks with data dependencies.
 *
 * Pipeline Parallelism:
 *   Stages connected by FIFO queues; each stage is a thread/process.
 *   Item flows through stages concurrently (assembly line model).
 *
 * Amdahl's Law:
 *   speedup ≤ 1 / ((1-p) + p/n)
 *   where p = parallel fraction, n = processors
 *
 * Gustafson's Law:
 *   S = n + (1-n)*p    or equivalently   S = n - p*(n-1)
 *   accounts for scaled problem size
 * ──────────────────────────────────────────────────────────────────────── */

/* Operation on a single element (map) */
typedef void (*map_fn)(void *elem, void *context);

/* Combine two elements (reduce accumulator) */
typedef void (*reduce_fn)(const void *a, const void *b, void *result, void *context);

/* Binary associative op used in scan */
typedef void (*scan_op)(const void *left, const void *right, void *result, void *context);

/* ── Data chunk descriptor ───────────────────────────────────────────── */
typedef struct {
    void   *data;       /* pointer to start of chunk */
    size_t  count;       /* number of elements */
    size_t  elem_size;   /* size of each element in bytes */
    int     chunk_id;    /* 0-based chunk index */
} data_chunk_t;

/* ── Task graph (DAG) node ───────────────────────────────────────────── */
#define TASK_GRAPH_MAX_EDGES 16

typedef struct task_node task_node_t;

typedef void (*task_work_fn)(task_node_t *node, void *global_ctx);

struct task_node {
    int             id;
    const char     *name;
    task_work_fn    work;
    void           *local_data;
    int             indegree;
    int             outdegree;
    task_node_t    *deps[TASK_GRAPH_MAX_EDGES];  /* incoming edges */
    task_node_t    *succ[TASK_GRAPH_MAX_EDGES];  /* outgoing edges */
    int             visited;   /* for topological sort */
    int             completed; /* execution flag */
};

/* ── Pipeline stage descriptor ────────────────────────────────────────── */
#define PIPELINE_QUEUE_CAP 256

typedef struct pipeline_stage {
    const char *name;
    void      *queue;              /* ring buffer of items */
    size_t     queue_cap;
    size_t     head;
    size_t     tail;
    size_t     count;
    /* output → next stage's queue pointer */
    void      *next_queue;
} pipeline_stage_t;

/* ── API prototypes ──────────────────────────────────────────────────── */

/* Data parallel map: apply fn to range [start, end) with stride */
void dp_map_sequential(void *data, size_t count, size_t elem_size,
                       map_fn fn, void *context);

/* Data parallel reduce (sequential, single-threaded reference) */
void dp_reduce_sequential(const void *data, size_t count, size_t elem_size,
                          void *result, reduce_fn fn, void *context);

/* Exclusive scan (Blelloch-style, sequential reference) */
void dp_scan_exclusive(const void *input, void *output,
                       size_t count, size_t elem_size,
                       scan_op op, void *context);

/* Inclusive scan */
void dp_scan_inclusive(const void *input, void *output,
                       size_t count, size_t elem_size,
                       scan_op op, void *context);

/* Split data into num_chunks chunks, returning array of data_chunk_t */
int dp_split_chunks(void *data, size_t total_count, size_t elem_size,
                    int num_chunks, data_chunk_t *chunks);

/* Compute Amdahl speedup: parallel_fraction [0,1], num_proc */
double amdahl_speedup(double parallel_fraction, int num_proc);

/* Compute Gustafson scaled speedup */
double gustafson_speedup(double parallel_fraction, int num_proc);

/* ── Task graph operations ───────────────────────────────────────────── */

/* Add a dependency edge: parent → child */
int task_graph_add_edge(task_node_t *parent, task_node_t *child);

/* Topological sort (Kahn's algorithm), returns sorted array (malloc'd) */
int task_graph_topo_sort(task_node_t **nodes, int num_nodes,
                         task_node_t ***sorted_out);

/* Execute task DAG sequentially respecting topological order */
int task_graph_execute(task_node_t **nodes, int num_nodes, void *global_ctx);

/* ── Pipeline operations ──────────────────────────────────────────────── */

void pipeline_stage_init(pipeline_stage_t *stage, const char *name,
                         size_t item_size, size_t capacity);

int pipeline_stage_push(pipeline_stage_t *stage, const void *item,
                        size_t item_size);

int pipeline_stage_pop(pipeline_stage_t *stage, void *out, size_t item_size);

void pipeline_stage_chain(pipeline_stage_t *upstream,
                          pipeline_stage_t *downstream);

#ifdef __cplusplus
}
#endif

#endif /* DATA_TASK_PARALLEL_H */
