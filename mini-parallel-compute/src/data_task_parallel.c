#include "data_task_parallel.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ── Data-parallel map (sequential reference) ────────────────────────── */
void dp_map_sequential(void *data, size_t count, size_t elem_size,
                       map_fn fn, void *context)
{
    size_t i;
    char *base = (char *)data;
    for (i = 0; i < count; i++) {
        fn(base + i * elem_size, context);
    }
}

/* ── Data-parallel reduce (sequential reference) ─────────────────────── */
void dp_reduce_sequential(const void *data, size_t count, size_t elem_size,
                          void *result, reduce_fn fn, void *context)
{
    size_t i;
    const char *base = (const char *)data;

    if (count == 0) return;

    /* start with first element as accumulator */
    memcpy(result, base, elem_size);

    for (i = 1; i < count; i++) {
        void *temp = malloc(elem_size);
        if (!temp) return;
        memcpy(temp, result, elem_size);
        fn(temp, base + i * elem_size, result, context);
        free(temp);
    }
}

/* ── Exclusive scan (Blelloch-style reference) ─────────────────────────
 * output[0] = identity, output[i] = reduce(input[0..i-1]) */
void dp_scan_exclusive(const void *input, void *output,
                       size_t count, size_t elem_size,
                       scan_op op, void *context)
{
    size_t i;
    const char *in  = (const char *)input;
    char       *out = (char *)output;

    if (count == 0) return;
    if (count == 1) {
        memset(out, 0, elem_size); /* identity */
        return;
    }

    /* allocate temporary accumulator */
    void *acc = malloc(elem_size);
    if (!acc) return;

    memset(out, 0, elem_size);          /* output[0] = identity */
    memcpy(acc, in, elem_size);         /* acc = input[0] */

    for (i = 1; i < count; i++) {
        memcpy(out + i * elem_size, acc, elem_size);   /* output[i] = acc */
        op(acc, in + i * elem_size, acc, context);     /* acc += input[i] */
    }

    free(acc);
}

/* ── Inclusive scan ────────────────────────────────────────────────────
 * output[i] = reduce(input[0..i]) */
void dp_scan_inclusive(const void *input, void *output,
                       size_t count, size_t elem_size,
                       scan_op op, void *context)
{
    size_t i;
    const char *in  = (const char *)input;
    char       *out = (char *)output;

    if (count == 0) return;

    void *acc = malloc(elem_size);
    if (!acc) return;

    memcpy(acc, in, elem_size);
    memcpy(out, acc, elem_size);        /* output[0] = input[0] */

    for (i = 1; i < count; i++) {
        op(acc, in + i * elem_size, acc, context);
        memcpy(out + i * elem_size, acc, elem_size);
    }

    free(acc);
}

/* ── Split data into chunks ──────────────────────────────────────────── */
int dp_split_chunks(void *data, size_t total_count, size_t elem_size,
                    int num_chunks, data_chunk_t *chunks)
{
    int i;
    size_t base_count, remainder;
    char *base = (char *)data;

    if (num_chunks <= 0 || total_count == 0) return -1;

    base_count = total_count / (size_t)num_chunks;
    remainder  = total_count % (size_t)num_chunks;

    for (i = 0; i < num_chunks; i++) {
        size_t chunk_start = (size_t)i * base_count +
                             ((size_t)i < remainder ? (size_t)i : remainder);
        chunks[i].data       = base + chunk_start * elem_size;
        chunks[i].count       = base_count + ((size_t)i < remainder ? 1 : 0);
        chunks[i].elem_size   = elem_size;
        chunks[i].chunk_id    = i;
    }

    return num_chunks;
}

/* ── Amdahl speedup ──────────────────────────────────────────────────── */
double amdahl_speedup(double parallel_fraction, int num_proc)
{
    if (num_proc <= 0) return 0.0;
    if (parallel_fraction < 0.0) parallel_fraction = 0.0;
    if (parallel_fraction > 1.0) parallel_fraction = 1.0;

    if (num_proc == 1) return 1.0;
    if (parallel_fraction == 0.0) return 1.0;

    return 1.0 / ((1.0 - parallel_fraction) + parallel_fraction / (double)num_proc);
}

/* ── Gustafson speedup ─────────────────────────────────────────────────
 * S(n) = n - alpha*(n-1) where alpha = serial fraction = 1-p
 *      = n - (1-p)*(n-1) = 1 + p*(n-1)
 * Reference: Gustafson (1988), "Reevaluating Amdahl's Law", CACM 31(5). */
double gustafson_speedup(double parallel_fraction, int num_proc)
{
    double n = (double)num_proc;
    if (num_proc <= 0) return 0.0;
    if (parallel_fraction < 0.0) parallel_fraction = 0.0;
    if (parallel_fraction > 1.0) parallel_fraction = 1.0;

    /* S = n - (1-p)*(n-1) = 1 + p*(n-1) */
    return 1.0 + parallel_fraction * (n - 1.0);
}

/* ── Task graph: add edge parent → child ─────────────────────────────── */
int task_graph_add_edge(task_node_t *parent, task_node_t *child)
{
    if (!parent || !child) return -1;
    if (parent->outdegree >= TASK_GRAPH_MAX_EDGES) return -1;
    if (child->indegree  >= TASK_GRAPH_MAX_EDGES) return -1;

    parent->succ[parent->outdegree++] = child;
    child->deps[child->indegree++]    = parent;
    return 0;
}

/* ── Topological sort (Kahn's algorithm) ─────────────────────────────── */
int task_graph_topo_sort(task_node_t **nodes, int num_nodes,
                         task_node_t ***sorted_out)
{
    int *indeg = NULL;
    int *queue = NULL;
    int qhead = 0, qtail = 0;
    int idx = 0;
    task_node_t **sorted;
    int i, j;

    if (!nodes || num_nodes <= 0 || !sorted_out) return -1;

    sorted = (task_node_t **)malloc((size_t)num_nodes * sizeof(task_node_t *));
    indeg  = (int *)malloc((size_t)num_nodes * sizeof(int));
    queue  = (int *)malloc((size_t)num_nodes * sizeof(int));
    if (!sorted || !indeg || !queue) {
        free(sorted); free(indeg); free(queue);
        return -1;
    }

    for (i = 0; i < num_nodes; i++) {
        indeg[i] = nodes[i]->indegree;
        nodes[i]->visited = 0;
    }

    /* enqueue nodes with indegree 0 */
    for (i = 0; i < num_nodes; i++) {
        if (indeg[i] == 0) {
            queue[qtail++] = i;
        }
    }

    while (qhead < qtail) {
        int u = queue[qhead++];
        sorted[idx++] = nodes[u];

        for (j = 0; j < nodes[u]->outdegree; j++) {
            task_node_t *v = nodes[u]->succ[j];
            int k;
            for (k = 0; k < num_nodes; k++) {
                if (nodes[k] == v) {
                    indeg[k]--;
                    if (indeg[k] == 0) queue[qtail++] = k;
                    break;
                }
            }
        }
    }

    free(indeg);
    free(queue);

    if (idx != num_nodes) {
        /* cycle detected */
        free(sorted);
        return -2;
    }

    *sorted_out = sorted;
    return num_nodes;
}

/* ── Execute task DAG ────────────────────────────────────────────────── */
int task_graph_execute(task_node_t **nodes, int num_nodes, void *global_ctx)
{
    task_node_t **sorted;
    int count, i;

    count = task_graph_topo_sort(nodes, num_nodes, &sorted);
    if (count < 0) return count;

    for (i = 0; i < count; i++) {
        sorted[i]->work(sorted[i], global_ctx);
        sorted[i]->completed = 1;
    }

    free(sorted);
    return 0;
}

/* ── Pipeline stage init ─────────────────────────────────────────────── */
void pipeline_stage_init(pipeline_stage_t *stage, const char *name,
                         size_t item_size, size_t capacity)
{
    memset(stage, 0, sizeof(*stage));
    stage->name      = name;
    stage->queue_cap = capacity;
    stage->queue     = malloc(item_size * capacity);
    stage->head      = 0;
    stage->tail      = 0;
    stage->count     = 0;
    stage->next_queue = NULL;
}

/* ── Pipeline push ───────────────────────────────────────────────────── */
int pipeline_stage_push(pipeline_stage_t *stage, const void *item,
                        size_t item_size)
{
    char *q = (char *)stage->queue;
    if (!stage->queue) return -1;
    if (stage->count >= stage->queue_cap) return -1; /* full */

    memcpy(q + stage->tail * item_size, item, item_size);
    stage->tail = (stage->tail + 1) % stage->queue_cap;
    stage->count++;
    return 0;
}

/* ── Pipeline pop ────────────────────────────────────────────────────── */
int pipeline_stage_pop(pipeline_stage_t *stage, void *out, size_t item_size)
{
    char *q = (char *)stage->queue;
    if (!stage->queue) return -1;
    if (stage->count == 0) return -1; /* empty */

    memcpy(out, q + stage->head * item_size, item_size);
    stage->head = (stage->head + 1) % stage->queue_cap;
    stage->count--;
    return 0;
}

/* ── Chain two pipeline stages ───────────────────────────────────────── */
void pipeline_stage_chain(pipeline_stage_t *upstream,
                          pipeline_stage_t *downstream)
{
    if (upstream && downstream) {
        upstream->next_queue = downstream;
    }
}
