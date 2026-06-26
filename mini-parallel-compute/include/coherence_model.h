#ifndef COHERENCE_MODEL_H
#define COHERENCE_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ?? Cache Coherence & Memory Consistency Models ???????????????????????????
 *
 * Two distinct but related concepts:
 *
 * Cache Coherence (hardware protocol):
 *   Ensures all processors see a consistent view of each individual memory
 *   location. Typically implemented via snooping or directory protocols.
 *   The MESI protocol (Modify/Exclusive/Shared/Invalid) is the classic
 *   snooping protocol used in x86 and many other architectures.
 *
 * Memory Consistency (programming model):
 *   Defines the order in which memory operations appear to execute across
 *   processors. The model determines what values a read may return.
 *   - Sequential Consistency (SC, Lamport 1979): all operations appear
 *     in a single global total order respecting program order. Intuitive
 *     but expensive to implement.
 *   - Total Store Order (TSO, used by x86): writes are buffered; a read
 *     can bypass a previous write (store-to-load forwarding). Writes from
 *     one processor are seen in order by all others.
 *   - Relaxed Memory Order (RMO, used by ARM/PowerPC): only explicit
 *     fences enforce ordering; aggressive reordering allowed.
 *
 * False Sharing:
 *   Two threads modify different variables that happen to lie on the same
 *   cache line (typically 64 bytes). The cache coherence protocol treats
 *   the whole line as a unit, causing ping-pong invalidations even though
 *   the threads never touch each other's data.  Solved by padding or
 *   aligning data to cache-line boundaries.
 *
 * NUMA (Non-Uniform Memory Access):
 *   Memory access latency depends on which NUMA node the memory is
 *   attached to relative to the accessing core. Local access is fast;
 *   remote access incurs additional latency (1.5x-3x).  First-touch
 *   policy: the NUMA node of the first thread to write a page becomes
 *   the home node for that page.  libnuma provides numa_alloc_* APIs.
 *
 * MESI State Machine:
 *   M (Modified):   cache line dirty, exclusive owner, must write back
 *   E (Exclusive):   cache line clean, exclusive owner, can upgrade to M
 *   S (Shared):     cache line clean, may be shared with other caches
 *   I (Invalid):    cache line not present or stale
 *   Transitions triggered by: local read/write, remote read/write,
 *   cache eviction, snoop requests from other caches.
 * ???????????????????????????????????????????????????????????????????????? */

/* MESI protocol states */
typedef enum {
    MESI_MODIFIED  = 0,
    MESI_EXCLUSIVE = 1,
    MESI_SHARED    = 2,
    MESI_INVALID   = 3
} mesi_state_t;

/* Memory consistency models */
typedef enum {
    MC_SEQUENTIAL_CONSISTENCY = 0,  /* Lamport 1979 */
    MC_TOTAL_STORE_ORDER      = 1,  /* x86-TSO */
    MC_RELAXED_MEMORY_ORDER   = 2,  /* ARM/Power */
    MC_RELEASE_CONSISTENCY    = 3   /* acquire/release only */
} mem_consistency_t;

/* ?? MESI Protocol Simulation ???????????????????????????????????????????? */

/**
 * mesi_state_name ? human-readable name for MESI state.
 */
const char *mesi_state_name(mesi_state_t state);

/**
 * mesi_transition ? compute next MESI state given an event.
 *
 * Events:
 *   'R' = Local Read, 'W' = Local Write
 *   'r' = Remote Read (snoop), 'w' = Remote Write (snoop)
 *   'E' = Eviction (cache replacement)
 *
 * @param current  current cache line state
 * @param event    triggering event (single char: R/W/r/w/E)
 * @param next     output: resulting cache line state
 * @return 0 on success, -1 on invalid event
 */
int mesi_transition(mesi_state_t current, char event, mesi_state_t *next);

/**
 * mesi_is_stable ? check if a state is stable (no pending write-back).
 * Only Modified state requires eventual write-back.
 */
int mesi_is_stable(mesi_state_t state);

/* ?? False Sharing ???????????????????????????????????????????????????????? */

/**
 * cache_line_size ? return the cache line size for the current platform.
 * Defaults to 64 bytes (most common: x86, ARMv8, POWER).
 */
int cache_line_size(void);

/**
 * false_sharing_detect ? detect if two variables likely share a cache line.
 * Variables that share a cache line and are written by different threads
 * will cause false sharing. Padding or aligning to cache-line boundaries
 * eliminates the problem.
 *
 * @param a     address of first variable
 * @param b     address of second variable
 * @return 1 if likely on same cache line, 0 otherwise
 */
int false_sharing_detect(const void *a, const void *b);

/**
 * cache_line_pad_size ? return padding needed to align next field to
 * the start of a new cache line, given the current offset.
 *
 * Example usage:
 *   struct { int field1; char pad[cache_line_pad_size(offsetof(...,field1)+sizeof(int))]; int field2; };
 * @param current_offset  current byte offset within the struct
 * @return number of padding bytes needed
 */
int cache_line_pad_size(int current_offset);

/**
 * false_sharing_penalty_model ? estimate cycles lost to false sharing.
 * Each invalidation costs ~100-300 cycles on modern x86.
 * @param num_writers   number of threads writing to same cache line
 * @param writes_per_ms writes per millisecond per thread
 * @return estimated cycles lost per millisecond
 */
double false_sharing_penalty_model(int num_writers, double writes_per_ms);

/* ?? NUMA Awareness ?????????????????????????????????????????????????????? */

#define NUMA_MAX_NODES 16

typedef struct {
    int    node_id;
    int    num_cores;
    char   name[64];
} numa_node_info_t;

typedef struct {
    int              num_nodes;
    int              total_cores;
    numa_node_info_t nodes[NUMA_MAX_NODES];
} numa_topology_t;

/**
 * numa_get_topology ? query system NUMA topology.
 * On Linux, reads /sys/devices/system/node/.
 * Returns fabricated topology on non-Linux systems for reference.
 * @param topo  output topology structure
 * @return 0 on success, -1 on failure
 */
int numa_get_topology(numa_topology_t *topo);

/**
 * numa_node_of_address ? determine which NUMA node an address belongs to.
 * Uses a simple model based on page-level allocation.
 * @param ptr   memory address
 * @return NUMA node id, or -1 if unknown
 */
int numa_node_of_address(const void *ptr);

/**
 * numa_first_touch_policy ? simulate first-touch NUMA page placement.
 * Given an array of N pages and a thread-to-node mapping, return the
 * home node for each page based on which thread first writes to it.
 *
 * @param num_pages        total pages in the allocation
 * @param thread_for_page  array[num_pages]: which thread first touches each page
 * @param thread_nodes     array[num_threads]: NUMA node for each thread
 * @param home_node        output[num_pages]: assigned home node per page
 * @return 0 on success, -1 on error
 */
int numa_first_touch_policy(int num_pages,
                            const int *thread_for_page,
                            const int *thread_nodes,
                            int num_threads,
                            int *home_node);

/**
 * numa_remote_access_ratio ? estimate fraction of remote memory accesses
 * given page placement and thread-to-node mapping.
 * @return ratio in [0,1]; 0 = all local, 1 = all remote
 */
double numa_remote_access_ratio(int num_pages,
                                const int *home_node,
                                const int *access_thread,
                                const int *thread_nodes,
                                int num_threads);

/* ?? Memory Consistency Model Checker ????????????????????????????????????? */

/**
 * mem_consistency_name ? human-readable name for the consistency model.
 */
const char *mem_consistency_name(mem_consistency_t model);

/**
 * mem_order_is_reordered ? check if a given reordering is allowed.
 *
 * Common reordering types:
 *   "WR" = Write?Read  (store?load)
 *   "WW" = Write?Write (store?store)
 *   "RW" = Read?Write  (load?store)
 *   "RR" = Read?Read   (load?load)
 *
 * @param model    memory consistency model
 * @param reorder  two-char reordering type (e.g., "WR")
 * @return 1 if reordering is allowed, 0 if forbidden
 */
int mem_order_is_reordered(mem_consistency_t model, const char *reorder);

/**
 * mem_order_fence_cost ? estimate cycles cost of a memory fence.
 * @param model  memory consistency model
 * @return estimated cycles for a full memory barrier
 */
int mem_order_fence_cost(mem_consistency_t model);

/* ?? Store Buffer Simulation ?????????????????????????????????????????????? */

#define SB_CAPACITY 8

/**
 * store_buffer_model ? demonstrate TSO store buffer behavior.
 * Simulates a simple processor store buffer with bypass forwarding.
 *
 * In TSO (x86):
 *   1. Store goes into store buffer (visible to local core immediately).
 *   2. Store drains to cache/memory asynchronously.
 *   3. A load checks the store buffer first (store-to-load forwarding).
 *   4. This means: a thread can see its own writes before others do.
 *
 * @param operations  sequence of store ('S',value) and load ('L',0) ops
 * @param count       number of operations
 * @param visible     output: value visible to remote observer after each op
 * @param max_visible max entries in visible array
 */
void store_buffer_model(const char *operations, const int *values,
                        int count, int *visible, int max_visible);

#ifdef __cplusplus
}
#endif

#endif /* COHERENCE_MODEL_H */
