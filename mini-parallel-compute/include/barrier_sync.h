#ifndef BARRIER_SYNC_H
#define BARRIER_SYNC_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Barrier Synchronization Overview ──────────────────────────────────────
 *
 * A barrier is a synchronization point where N threads must all arrive
 * before any can proceed. Fundamental to SPMD and fork-join models.
 *
 * Barrier Taxonomy:
 *   Centralized:  single shared counter, O(1) per arrival, O(N) contention
 *   Tree-based:   log-depth combining, O(log N) latency, O(N) messages
 *   Dissemination: O(log N) rounds, partner-based, flat structure
 *   Tournament:   pairwise arrival, winner proceeds up the tree
 *
 * Lower Bound (Dwork, Herlihy, Waarts 1997):
 *   Any software barrier with N threads requires Ω(log N) RMRs (remote
 *   memory references) in the worst case under cache-coherent shared memory.
 *
 * Sense-Reversing Optimization (Scott & Mellor-Crummey 1991):
 *   Avoids the "reset race" of simple centralized barriers by toggling
 *   a per-barrier sense flag. Threads arrive when count reaches 0,
 *   then flip sense; next barrier uses opposite sense automatically.
 *
 * Combining Tree Barrier (Yew, Tzeng, Lawrie 1987):
 *   Threads form a k-ary tree. Each internal node waits for k children,
 *   then signals its parent. At root, signal propagates back down.
 *   Enables reduction (e.g., global sum) during barrier synchronisation.
 *
 * Dissemination Barrier (Hensgen, Finkel, Manber 1988):
 *   Each thread communicates with ⌈log₂ N⌉ partners in successive rounds.
 *   After log N rounds, all threads are synchronized. No centralized
 *   bottleneck; completely flat topology.
 * ──────────────────────────────────────────────────────────────────────── */

/* Barrier type enumeration */
typedef enum {
    BARRIER_CENTRALIZED   = 0,
    BARRIER_SENSE_REVERSING,
    BARRIER_TREE,
    BARRIER_DISSEMINATION
} barrier_type_t;

/* ── Centralized Barrier ───────────────────────────────────────────────── */
typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t  cond;
    int             count;
    int             num_threads;
    int             phase;
} central_barrier_t;

/**
 * central_barrier_init — initialize a centralized counter barrier.
 * Complexity: O(1).
 */
void central_barrier_init(central_barrier_t *bar, int count);

/**
 * central_barrier_destroy — release OS resources held by the barrier.
 */
void central_barrier_destroy(central_barrier_t *bar);

/**
 * central_barrier_wait — wait at barrier until all threads arrive.
 * Blocks calling thread until count threads have called wait().
 * Automatically resets via phase counter for consecutive barriers.
 */
void central_barrier_wait(central_barrier_t *bar);

/* ── Sense-Reversing Barrier ───────────────────────────────────────────── */

#define SR_MAX_THREADS 128

typedef struct {
    int      num_threads;
    int      count;
    int      sense;
    int      local_sense[SR_MAX_THREADS];
    char     _pad[64];             /* cache-line padding */
} sense_reversing_barrier_t;

/**
 * sr_barrier_init — initialize a sense-reversing barrier.
 * Reference: Mellor-Crummey & Scott (1991), ACM TOPLAS 13(4).
 */
void sr_barrier_init(sense_reversing_barrier_t *bar, int num_threads);

/**
 * sr_barrier_wait — wait at the sense-reversing barrier.
 * Uses local-sense flag to avoid reset race.
 * @param thread_id unique id in [0, num_threads-1]
 */
void sr_barrier_wait(sense_reversing_barrier_t *bar, int thread_id);

/* ── Combining Tree Barrier ────────────────────────────────────────────── */

#define TREE_MAX_CHILDREN 4
#define TREE_MAX_THREADS   256

typedef struct tree_barrier_node {
    int             id;
    int             arity;
    int             children[TREE_MAX_CHILDREN];
    int             parent;
    int             arrivals;
    int             sense;
    double          reduction_value;
} tree_barrier_node_t;

typedef struct {
    int                  num_threads;
    int                  num_nodes;
    tree_barrier_node_t  nodes[TREE_MAX_THREADS * 2];
    int                  leaf_start;
} tree_barrier_t;

/**
 * tree_barrier_init — construct a k-ary combining tree barrier.
 * Reference: Yew, Tzeng, Lawrie (1987), IEEE TC-36(4).
 */
void tree_barrier_init(tree_barrier_t *bar, int num_threads, int arity);

/**
 * tree_barrier_wait — wait at the combining tree barrier with reduction.
 * @param node     pointer to this thread's leaf node
 * @param my_value value to contribute; reduction result via node->reduction_value
 */
void tree_barrier_wait(tree_barrier_node_t *node, double my_value);

/**
 * tree_barrier_get_leaf — get the leaf node for a given thread.
 */
tree_barrier_node_t *tree_barrier_get_leaf(tree_barrier_t *bar, int thread_id);

/* ── Dissemination Barrier ──────────────────────────────────────────────── */

#define DIS_MAX_THREADS 128

typedef struct {
    int num_threads;
    int flags[DIS_MAX_THREADS][2];
    int parity[DIS_MAX_THREADS];
} dissemination_barrier_t;

/**
 * dis_barrier_init — initialize a dissemination barrier.
 * Reference: Hensgen, Finkel, Manber (1988), IJPP 17(1).
 */
void dis_barrier_init(dissemination_barrier_t *bar, int num_threads);

/**
 * dis_barrier_wait — wait at the dissemination barrier.
 * @param thread_id unique id in [0, num_threads-1]
 */
void dis_barrier_wait(dissemination_barrier_t *bar, int thread_id);

/* ── Barrier Performance Model ──────────────────────────────────────────── */

/**
 * barrier_latency_model — estimate barrier latency in nanoseconds.
 * Reference: Dwork, Herlihy, Waarts (1997), lower bound Ω(log N) RMRs.
 */
double barrier_latency_model(int num_threads, barrier_type_t type);

/**
 * barrier_contention_estimate — estimate contention fraction [0,1].
 */
double barrier_contention_estimate(int num_threads, barrier_type_t type);

#ifdef __cplusplus
}
#endif

#endif /* BARRIER_SYNC_H */
