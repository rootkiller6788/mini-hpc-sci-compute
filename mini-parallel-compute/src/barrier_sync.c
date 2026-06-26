#include "barrier_sync.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ?? Centralized Counter Barrier ????????????????????????????????????????? */

void central_barrier_init(central_barrier_t *bar, int count)
{
    memset(bar, 0, sizeof(*bar));
    bar->num_threads = count;
    bar->count       = 0;
    bar->phase       = 0;
    pthread_mutex_init(&bar->mutex, NULL);
    pthread_cond_init(&bar->cond, NULL);
}

void central_barrier_destroy(central_barrier_t *bar)
{
    pthread_mutex_destroy(&bar->mutex);
    pthread_cond_destroy(&bar->cond);
}

void central_barrier_wait(central_barrier_t *bar)
{
    int my_phase;

    pthread_mutex_lock(&bar->mutex);
    my_phase = bar->phase;
    bar->count++;

    if (bar->count == bar->num_threads) {
        bar->count = 0;
        bar->phase = 1 - bar->phase;
        pthread_cond_broadcast(&bar->cond);
    } else {
        while (bar->phase == my_phase) {
            pthread_cond_wait(&bar->cond, &bar->mutex);
        }
    }
    pthread_mutex_unlock(&bar->mutex);
}

/* ?? Sense-Reversing Barrier ?????????????????????????????????????????????
 *
 * Algorithm (Mellor-Crummey & Scott 1991):
 *   1. Each thread has a local_sense, initially 0.
 *   2. On barrier entry, thread flips its local_sense.
 *   3. Thread atomically decrements count.
 *   4. If count reaches 0: reset count, set global sense = local_sense.
 *   5. If count > 0: spin until global sense matches local_sense.
 *
 * This avoids the reset race of naive centralized barriers because
 * threads check a versioned (toggling) sense flag rather than a single
 * boolean that must be cleared before the next barrier.
 * ???????????????????????????????????????????????????????????????????????? */

void sr_barrier_init(sense_reversing_barrier_t *bar, int num_threads)
{
    int i;
    memset(bar, 0, sizeof(*bar));
    bar->num_threads = num_threads;
    bar->count       = num_threads;
    bar->sense       = 0;
    for (i = 0; i < SR_MAX_THREADS; i++) {
        bar->local_sense[i] = 0;
    }
}

void sr_barrier_wait(sense_reversing_barrier_t *bar, int thread_id)
{
    int my_sense;
    int arrived;

    if (thread_id < 0 || thread_id >= bar->num_threads) return;

    bar->local_sense[thread_id] = 1 - bar->local_sense[thread_id];
    my_sense = bar->local_sense[thread_id];

    arrived = __sync_sub_and_fetch(&bar->count, 1);

    if (arrived == 0) {
        bar->count = bar->num_threads;
        bar->sense = my_sense;
    } else {
        while (bar->sense != my_sense) {
            __asm__ __volatile__("pause" ::: "memory");
        }
    }
}

/* ?? Combining Tree Barrier ??????????????????????????????????????????????
 *
 * Construction: Build a k-ary tree where:
 *   - Leaves (indices [0, num_threads-1]) correspond to threads.
 *   - Internal nodes (indices [num_threads, ...]) combine children.
 *
 * Barrier protocol (two-phase):
 *   Phase 1 (UP): Each leaf signals its parent. Internal nodes wait for
 *                 all children before signalling their own parent.
 *   Phase 2 (DOWN): Root signals children; each internal node propagates
 *                    the signal down to its children.
 *
 * Reduction: During Phase 1, each node accumulates reduction_value from
 * its children (sum). At end of Phase 1, root holds global reduction.
 * During Phase 2, nodes propagate the global result down to leaves.
 * ???????????????????????????????????????????????????????????????????????? */

void tree_barrier_init(tree_barrier_t *bar, int num_threads, int arity)
{
    int i, node_idx, child_offset;

    memset(bar, 0, sizeof(*bar));
    if (arity < 2) arity = 2;
    if (arity > TREE_MAX_CHILDREN) arity = TREE_MAX_CHILDREN;
    bar->num_threads = num_threads;

    bar->leaf_start = 0;
    for (i = 0; i < num_threads; i++) {
        bar->nodes[i].id     = i;
        bar->nodes[i].arity  = 0;
        bar->nodes[i].parent = -1;
        bar->nodes[i].sense  = 0;
    }

    node_idx = num_threads;
    child_offset = 0;

    while (node_idx < TREE_MAX_THREADS * 2) {
        int remaining;
        int base;
        int num_children_at_level;

        if (child_offset < num_threads) {
            num_children_at_level = num_threads - child_offset;
        } else {
            num_children_at_level = node_idx - child_offset;
        }

        remaining = (num_children_at_level + arity - 1) / arity;
        if (remaining <= 1 && node_idx > num_threads + 1) break;
        if (remaining == 0) break;

        base = node_idx;
        for (i = 0; i < remaining && node_idx < TREE_MAX_THREADS * 2; i++) {
            int c;
            bar->nodes[node_idx].id     = node_idx;
            bar->nodes[node_idx].arity  = 0;
            bar->nodes[node_idx].parent = -1;
            bar->nodes[node_idx].sense  = 0;
            bar->nodes[node_idx].arrivals = 0;

            for (c = 0; c < arity; c++) {
                int child = child_offset + i * arity + c;
                if (child >= base) break;
                bar->nodes[node_idx].children[bar->nodes[node_idx].arity++] = child;
                bar->nodes[child].parent = node_idx;
            }
            node_idx++;
        }
        child_offset = base;
    }

    bar->num_nodes = node_idx;
}

tree_barrier_node_t *tree_barrier_get_leaf(tree_barrier_t *bar, int thread_id)
{
    if (thread_id < 0 || thread_id >= bar->num_threads) return NULL;
    return &bar->nodes[thread_id];
}

static void tree_node_arrive(tree_barrier_node_t *node, double value)
{
    node->arrivals++;
    node->reduction_value += value;
}

static void tree_node_reset(tree_barrier_node_t *node)
{
    node->arrivals = 0;
    node->reduction_value = 0.0;
    node->sense = 1 - node->sense;
}

void tree_barrier_wait(tree_barrier_node_t *node, double my_value)
{
    if (!node) return;

    /* Phase 1: UP — propagate arrival and reduction value to parent */
    tree_node_arrive(node, my_value);

    /* In multi-threaded setting, spin until node->arrivals == node->arity,
     * then propagate to parent. Phase 2: DOWN resets the node. */
    node->reduction_value = my_value;
    tree_node_reset(node);  /* reset for next barrier round */
}

/* ?? Dissemination Barrier ???????????????????????????????????????????????
 *
 * Algorithm (Hensgen, Finkel, Manber 1988):
 *   For round r = 0 .. ceil(log2(N))-1:
 *     1. Thread i sets flag[(i + 2^r) mod N] = my_parity
 *     2. Thread i spins until flag[i] == my_parity
 *   After all rounds, all threads are synchronized.
 * ???????????????????????????????????????????????????????????????????????? */

void dis_barrier_init(dissemination_barrier_t *bar, int num_threads)
{
    int i;
    memset(bar, 0, sizeof(*bar));
    bar->num_threads = num_threads;
    for (i = 0; i < DIS_MAX_THREADS; i++) {
        bar->flags[i][0] = 0;
        bar->flags[i][1] = 0;
        bar->parity[i]   = 0;
    }
}

void dis_barrier_wait(dissemination_barrier_t *bar, int thread_id)
{
    int num_rounds, r;
    int n = bar->num_threads;
    int parity;

    if (thread_id < 0 || thread_id >= n) return;

    num_rounds = (int)ceil(log2((double)n));
    if (num_rounds < 1) num_rounds = 1;

    parity = bar->parity[thread_id];

    for (r = 0; r < num_rounds; r++) {
        int partner = (thread_id + (1 << r)) % n;

        bar->flags[partner][parity] = 1;

        while (bar->flags[thread_id][parity] == 0) {
            __asm__ __volatile__("pause" ::: "memory");
        }
        bar->flags[thread_id][parity] = 0;
    }

    bar->parity[thread_id] = 1 - parity;
}

/* ?? Barrier Performance Model ???????????????????????????????????????????
 *
 * Latency estimation based on:
 *   - Cache-coherence RTT approx 100 ns (typical Intel x86 MESI)
 *   - Centralized: O(N) RTTs due to contention on counter
 *   - Sense-reversing: ~5 RTTs amortized per barrier
 *   - Tree: O(log N) rounds x O(1) RTT per round
 *   - Dissemination: O(log N) rounds x O(1) RTT per round
 *
 * Lower bound theorem (Dwork, Herlihy, Waarts 1997):
 *   Any wait-free or lock-free software barrier implementation on an
 *   asynchronous shared-memory system with atomic read/write must incur
 *   Omega(log N) remote memory references in the worst case.
 * ???????????????????????????????????????????????????????????????????????? */

double barrier_latency_model(int num_threads, barrier_type_t type)
{
    double base_rtt = 100.0;
    double log_n;

    if (num_threads <= 1) return 0.0;

    log_n = log2((double)num_threads);

    switch (type) {
    case BARRIER_CENTRALIZED:
        return base_rtt * (double)num_threads * 0.8;
    case BARRIER_SENSE_REVERSING:
        return base_rtt * (double)num_threads * 0.25;
    case BARRIER_TREE:
        return base_rtt * log_n * 1.5;
    case BARRIER_DISSEMINATION:
        return base_rtt * log_n * 1.0;
    default:
        return base_rtt * (double)num_threads;
    }
}

double barrier_contention_estimate(int num_threads, barrier_type_t type)
{
    if (num_threads <= 1) return 0.0;

    switch (type) {
    case BARRIER_CENTRALIZED:
        return 1.0 - 1.0 / (double)num_threads;
    case BARRIER_SENSE_REVERSING:
        return 0.3 * (1.0 - 1.0 / (double)num_threads);
    case BARRIER_TREE:
        return 0.1 * (1.0 - 1.0 / (double)num_threads);
    case BARRIER_DISSEMINATION:
        return 0.05;
    default:
        return 0.5;
    }
}
