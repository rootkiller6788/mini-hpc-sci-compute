#include "coherence_model.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ?? MESI Protocol Simulation ????????????????????????????????????????????
 *
 * State transition table (Papamarcos & Patel 1984):
 *
 * Current | Event | Next    | Notes
 * --------|-------|---------|---------------------------
 * I       | R     | E or S  | E if exclusive, S if shared
 * I       | W     | M       | read-for-ownership (RFO)
 * I       | r     | I       | remote read, no effect
 * I       | w     | I       | remote write, no effect
 * E       | R     | E       | local read, stays exclusive
 * E       | W     | M       | local write, upgrade to modified
 * E       | r     | S       | remote read, share the line
 * E       | w     | I       | remote write, invalidate
 * S       | R     | S       | local read, stays shared
 * S       | W     | M       | local write, upgrade + invalidate others
 * S       | r     | S       | remote read, stays shared
 * S       | w     | I       | remote write, invalidate
 * M       | R     | M       | local read, stays modified
 * M       | W     | M       | local write, stays modified
 * M       | r     | S       | remote read, write-back then share
 * M       | w     | I       | remote write, write-back then invalidate
 * Any     | E     | I       | eviction, write-back if M
 * ???????????????????????????????????????????????????????????????????????? */

const char *mesi_state_name(mesi_state_t state)
{
    switch (state) {
    case MESI_MODIFIED:  return "Modified";
    case MESI_EXCLUSIVE: return "Exclusive";
    case MESI_SHARED:    return "Shared";
    case MESI_INVALID:   return "Invalid";
    default:             return "Unknown";
    }
}

int mesi_transition(mesi_state_t current, char event, mesi_state_t *next)
{
    if (!next) return -1;

    switch (current) {
    case MESI_INVALID:
        switch (event) {
        case 'R': *next = MESI_EXCLUSIVE; return 0; /* assume exclusive */
        case 'W': *next = MESI_MODIFIED;  return 0; /* RFO: read-for-ownership */
        case 'r': *next = MESI_INVALID;   return 0;
        case 'w': *next = MESI_INVALID;   return 0;
        case 'E': *next = MESI_INVALID;   return 0; /* eviction from invalid = nop */
        default:  return -1;
        }

    case MESI_EXCLUSIVE:
        switch (event) {
        case 'R': *next = MESI_EXCLUSIVE; return 0;
        case 'W': *next = MESI_MODIFIED;  return 0;
        case 'r': *next = MESI_SHARED;    return 0; /* snoop read: share */
        case 'w': *next = MESI_INVALID;   return 0; /* snoop write: invalidate */
        case 'E': *next = MESI_INVALID;   return 0;
        default:  return -1;
        }

    case MESI_SHARED:
        switch (event) {
        case 'R': *next = MESI_SHARED;   return 0;
        case 'W': *next = MESI_MODIFIED;  return 0; /* upgrade: invalidate all others */
        case 'r': *next = MESI_SHARED;   return 0;
        case 'w': *next = MESI_INVALID;  return 0; /* snoop write: invalidate */
        case 'E': *next = MESI_INVALID;  return 0;
        default:  return -1;
        }

    case MESI_MODIFIED:
        switch (event) {
        case 'R': *next = MESI_MODIFIED; return 0;
        case 'W': *next = MESI_MODIFIED; return 0;
        case 'r': *next = MESI_SHARED;   return 0; /* write-back, then share */
        case 'w': *next = MESI_INVALID;  return 0; /* write-back, then invalidate */
        case 'E': *next = MESI_INVALID;  return 0; /* evict: must write back */
        default:  return -1;
        }

    default:
        return -1;
    }
}

int mesi_is_stable(mesi_state_t state)
{
    return state != MESI_MODIFIED; /* only Modified requires write-back */
}

/* ?? False Sharing ????????????????????????????????????????????????????????
 *
 * Cache lines are typically 64 bytes on x86-64 and ARMv8.
 * When two unrelated variables share a cache line:
 *   - Thread A writes var1 ? cache line becomes Modified in core A.
 *   - Thread B writes var2 ? RFO invalidates line in core A.
 *   - Thread A writes var1 again ? another RFO invalidates line in core B.
 *   - Repeat: ping-pong effect even though var1 and var2 are independent.
 *
 * Solution: align each hot variable to its own cache line using padding:
 *   struct { int hot_var; char pad[64 - sizeof(int)]; };
 * or C11: alignas(64) int hot_var;
 * ???????????????????????????????????????????????????????????????????????? */

int cache_line_size(void)
{
    /* Common cache-line sizes:
     * x86-64: 64 bytes (since Pentium 4)
     * ARM Cortex-A: 64 bytes (Cortex-A53/A72)
     * Apple M1: 128 bytes
     * POWER9: 128 bytes
     * Default conservative estimate: 64 */
    return 64;
}

int false_sharing_detect(const void *a, const void *b)
{
    uintptr_t addr_a, addr_b;
    int line_size;

    if (!a || !b) return 0;

    line_size = cache_line_size();
    addr_a = (uintptr_t)a;
    addr_b = (uintptr_t)b;

    /* Same cache line if addresses differ by less than line_size
     * and the line-aligned address is the same. */
    if (addr_a > addr_b) {
        uintptr_t tmp = addr_a;
        addr_a = addr_b;
        addr_b = tmp;
    }

    /* Check overlap: addr_b is within line_size bytes of addr_a */
    return (addr_b - addr_a < (uintptr_t)line_size) ? 1 : 0;
}

int cache_line_pad_size(int current_offset)
{
    int line_size = cache_line_size();
    int next_boundary = ((current_offset + line_size - 1) / line_size) * line_size;
    return next_boundary - current_offset;
}

double false_sharing_penalty_model(int num_writers, double writes_per_ms)
{
    double rfo_latency_ns = 120.0;  /* typical RFO latency on x86 */
    double invalidation_cost_ns;
    double cycles_per_ns = 3.0;     /* assume 3 GHz clock */

    if (num_writers <= 1) return 0.0;

    /* Each writer invalidates (num_writers-1) other caches per write.
     * Total invalidations per ms = writes_per_ms * num_writers * (num_writers-1) */
    invalidation_cost_ns = writes_per_ms * (double)num_writers *
                           (double)(num_writers - 1) * rfo_latency_ns;

    return invalidation_cost_ns * cycles_per_ns;
}

/* ?? NUMA Topology ???????????????????????????????????????????????????????
 *
 * NUMA (Non-Uniform Memory Access) architectures partition memory
 * across multiple nodes, each with local memory and a set of cores.
 * Cross-node access incurs additional latency (typically 1.3x-2x).
 *
 * Linux: topology exposed via /sys/devices/system/node/nodeX/cpulist
 * and /sys/devices/system/node/nodeX/distance.
 *
 * First-touch policy: The physical page frame is allocated from the
 * NUMA node of the first core to write (or read, depending on kernel)
 * to that page.  This is the default policy in Linux.
 * ???????????????????????????????????????????????????????????????????????? */

int numa_get_topology(numa_topology_t *topo)
{
    if (!topo) return -1;

    memset(topo, 0, sizeof(*topo));

    /* For portability, fabricate a reasonable topology:
     * Assume 2 NUMA nodes with 4 cores each as reference model.
     * Real implementations should parse /sys on Linux. */
    topo->num_nodes   = 2;
    topo->total_cores = 8;

    topo->nodes[0].node_id   = 0;
    topo->nodes[0].num_cores = 4;
    snprintf(topo->nodes[0].name, sizeof(topo->nodes[0].name),
             "NUMA Node 0 (cores 0-3)");

    topo->nodes[1].node_id   = 1;
    topo->nodes[1].num_cores = 4;
    snprintf(topo->nodes[1].name, sizeof(topo->nodes[1].name),
             "NUMA Node 1 (cores 4-7)");

    return 0;
}

int numa_node_of_address(const void *ptr)
{
    uintptr_t addr;
    if (!ptr) return -1;

    addr = (uintptr_t)ptr;

    /* Simple heuristic: addresses in lower half of virtual address
     * space tend toward node 0, upper half toward higher nodes.
     * In practice, use move_pages() or /proc/pid/pagemap on Linux. */
    if (addr < ((uintptr_t)1 << 47)) {
        return 0;
    }
    return 1;
}

int numa_first_touch_policy(int num_pages,
                            const int *thread_for_page,
                            const int *thread_nodes,
                            int num_threads,
                            int *home_node)
{
    int i;

    if (!thread_for_page || !thread_nodes || !home_node) return -1;
    if (num_pages <= 0 || num_threads <= 0) return -1;

    for (i = 0; i < num_pages; i++) {
        int t = thread_for_page[i];
        if (t < 0 || t >= num_threads) return -1;
        home_node[i] = thread_nodes[t];
    }

    return 0;
}

double numa_remote_access_ratio(int num_pages,
                                const int *home_node,
                                const int *access_thread,
                                const int *thread_nodes,
                                int num_threads)
{
    int i;
    int remote_count = 0;

    if (num_pages <= 0 || !home_node || !access_thread || !thread_nodes)
        return 0.0;

    for (i = 0; i < num_pages; i++) {
        int t = access_thread[i];
        if (t < 0 || t >= num_threads) continue;
        if (home_node[i] != thread_nodes[t]) {
            remote_count++;
        }
    }

    return (double)remote_count / (double)num_pages;
}

/* ?? Memory Consistency Models ???????????????????????????????????????????
 *
 * Sequential Consistency (Lamport 1979):
 *   "The result of any execution is the same as if the operations of all
 *    processors were executed in some sequential order, and the operations
 *    of each individual processor appear in this sequence in the order
 *    specified by its program."
 *
 *   - All 4 reordering types (WR, WW, RW, RR) are FORBIDDEN.
 *   - Every load/store acts as a full memory fence.
 *   - Hardware cost: high. Requires in-order completion.
 *
 * TSO / x86-TSO (Sewell et al. 2010, formalized in x86-TSO model):
 *   - WR reordering ALLOWED (store?load, via store buffer bypass).
 *   - WW, RW, RR are all FORBIDDEN.
 *   - x86 provides: MFENCE (full barrier), LFENCE (load barrier),
 *     SFENCE (store barrier).
 *
 * Relaxed (ARMv8 / PowerPC):
 *   - ALL reorderings ALLOWED unless explicit fences used.
 *   - ARMv8: DMB ISH (data memory barrier, inner shareable domain),
 *     DMB SY (full system), ISB (instruction sync barrier).
 *   - PowerPC: sync (heavyweight), lwsync (lightweight), isync.
 *   - C11 atomics: memory_order_relaxed, acquire, release, acq_rel, seq_cst.
 *
 * Release Consistency (Gharachorloo et al. 1990):
 *   - Acquire: subsequent reads/writes NOT reordered before.
 *   - Release: prior reads/writes NOT reordered after.
 *   - DMB LD/ST on ARM; lwsync on Power.
 * ???????????????????????????????????????????????????????????????????????? */

const char *mem_consistency_name(mem_consistency_t model)
{
    switch (model) {
    case MC_SEQUENTIAL_CONSISTENCY: return "Sequential Consistency (SC)";
    case MC_TOTAL_STORE_ORDER:      return "Total Store Order (TSO/x86)";
    case MC_RELAXED_MEMORY_ORDER:   return "Relaxed Memory Order (ARM/Power)";
    case MC_RELEASE_CONSISTENCY:    return "Release Consistency (RC)";
    default:                        return "Unknown";
    }
}

int mem_order_is_reordered(mem_consistency_t model, const char *reorder)
{
    if (!reorder || strlen(reorder) < 2) return 0;

    switch (model) {
    case MC_SEQUENTIAL_CONSISTENCY:
        /* SC: no reordering allowed */
        return 0;

    case MC_TOTAL_STORE_ORDER:
        /* TSO: only store?load (WR) reordering allowed */
        return (reorder[0] == 'W' && reorder[1] == 'R');

    case MC_RELAXED_MEMORY_ORDER:
        /* RMO: all reorderings possible */
        return 1;

    case MC_RELEASE_CONSISTENCY:
        /* RC: WR and WW may reorder; acquire/release constrain RW and RR */
        if (reorder[0] == 'W' && reorder[1] == 'R') return 1;
        if (reorder[0] == 'W' && reorder[1] == 'W') return 1;
        return 0;

    default:
        return 0;
    }
}

int mem_order_fence_cost(mem_consistency_t model)
{
    switch (model) {
    case MC_SEQUENTIAL_CONSISTENCY:
        return 0;  /* implicit fences, no extra cost */
    case MC_TOTAL_STORE_ORDER:
        return 33; /* MFENCE: ~33 cycles on Skylake (Agner Fog) */
    case MC_RELAXED_MEMORY_ORDER:
        return 15; /* DMB: ~15 cycles on Cortex-A72 */
    case MC_RELEASE_CONSISTENCY:
        return 10; /* lighter weight acquire/release */
    default:
        return 20;
    }
}

/* ?? Store Buffer Simulation ?????????????????????????????????????????????
 *
 * Models a TSO-style store buffer:
 *   - 'S',value: store value into buffer
 *   - 'L',0:     load (checks buffer first, then memory)
 *
 * Store buffer drains in FIFO order to globally visible "memory".
 * The simulation helps understand why Dekker's algorithm (mutual
 * exclusion with plain stores) fails under TSO but works under SC.
 *
 * Dekker's Algorithm Under TSO:
 *   Thread A: flagA = 1; if (flagB == 0) { critical section }
 *   Thread B: flagB = 1; if (flagA == 0) { critical section }
 *   Under TSO, both threads can see the other's flag as 0 because
 *   their own store is still in the store buffer!  Both enter CS.
 *   Solution: use atomic stores with release semantics or MFENCE.
 * ???????????????????????????????????????????????????????????????????????? */

void store_buffer_model(const char *operations, const int *values,
                        int count, int *visible, int max_visible)
{
    int sb[SB_CAPACITY];      /* store buffer (FIFO) */
    int sb_head = 0, sb_tail = 0, sb_count = 0;
    int memory_value = 0;      /* globally visible memory */
    int i;

    if (!operations || !visible || max_visible <= 0) return;

    memset(sb, 0, sizeof(sb));

    for (i = 0; i < count && i < max_visible; i++) {
        char op = operations[i];

        if (op == 'S' && sb_count < SB_CAPACITY) {
            /* Store: buffer the value */
            sb[sb_tail] = values ? values[i] : 0;
            sb_tail = (sb_tail + 1) % SB_CAPACITY;
            sb_count++;
            /* Local core sees its own store (store-to-load forwarding).
             * Return the most recently stored value, which is at the
             * tail position (just written). */
            visible[i] = sb[(sb_tail - 1 + SB_CAPACITY) % SB_CAPACITY];
        } else if (op == 'L') {
            /* Load: check store buffer first (bypass/forwarding) */
            if (sb_count > 0) {
                /* Return most recent store (simplified: newest in FIFO) */
                visible[i] = sb[(sb_tail - 1 + SB_CAPACITY) % SB_CAPACITY];
            } else {
                visible[i] = memory_value;
            }
        } else if (op == 'F') {
            /* Fence: drain store buffer to memory */
            while (sb_count > 0) {
                memory_value = sb[sb_head];
                sb_head = (sb_head + 1) % SB_CAPACITY;
                sb_count--;
            }
            visible[i] = memory_value;
        } else if (op == 'D') {
            /* Drain: commit one entry from buffer to memory */
            if (sb_count > 0) {
                memory_value = sb[sb_head];
                sb_head = (sb_head + 1) % SB_CAPACITY;
                sb_count--;
            }
            visible[i] = memory_value;
        } else {
            visible[i] = memory_value;
        }
    }
}
