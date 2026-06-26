#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "c10k_patterns.h"

/* ── Helper: print separator ────────────────────────────────────────── */
static void print_sep(const char *title)
{
    printf("\n%s\n", title);
    printf("────────────────────────────────────────────────────────────────\n");
}

/* ── Helper: print hex memory pattern ───────────────────────────────── */
static void print_atomic_val(const char *label, int32_t val)
{
    printf("  %-20s = %d (0x%08X)\n", label, val, (unsigned)val);
}

int main(void)
{
    int i;

    printf("═══════════════════════════════════════════════════════════════\n");
    printf("  mini-parallel-compute: C10K Concurrency Patterns Demo\n");
    printf("═══════════════════════════════════════════════════════════════\n");

    /* ── Part 1: Reactor Pattern ───────────────────────────────────── */
    print_sep("Part 1: Reactor Pattern (Event Demultiplexer)");

    printf("\n  Reactor: synchronous event demultiplexer + handlers.\n");
    printf("  - Register file descriptors with interest masks.\n");
    printf("  - Event loop waits for readiness via epoll/select.\n");
    printf("  - Dispatches to handler callbacks.\n\n");

    {
        reactor_t r;
        if (reactor_init(&r) == 0) {
            printf("  Reactor created OK\n");
            printf("    Max FDs: %d\n", REACTOR_MAX_FDS);
            printf("    Ready to register handlers.\n");
            reactor_destroy(&r);
            printf("  Reactor destroyed.\n");
        } else {
            printf("  Reactor init not available on this platform.\n");
        }
    }

    /* ── Part 2: Proactor Pattern ──────────────────────────────────── */
    print_sep("Part 2: Proactor Pattern (Async I/O)");

    printf("\n  Proactor: initiates async I/O, handles completions.\n");
    printf("  - Application issues async read/write.\n");
    printf("  - OS performs I/O in background.\n");
    printf("  - Completion event fires handler callback.\n\n");

    {
        proactor_t p;
        if (proactor_init(&p, 32) == 0) {
            printf("  Proactor created OK\n");
            printf("    Max async ops: %d\n", p.max_ops);
            printf("    Current ops:   %d\n", p.num_ops);
            proactor_destroy(&p);
            printf("  Proactor destroyed.\n");
        } else {
            printf("  Proactor init not available on this platform.\n");
        }
    }

    /* ── Part 3: Concurrency Pattern Comparison ────────────────────── */
    print_sep("Part 3: C10K Patterns — Comparison");

    printf("\n  Pattern              | Threads | I/O Model    | Complexity\n");
    printf("  ─────────────────────┼─────────┼──────────────┼───────────\n");
    printf("  Thread-per-conn      | 10000   | blocking     | low\n");
    printf("  Event-driven         | 1       | non-blocking | medium\n");
    printf("  Reactor              | few     | non-blocking | medium\n");
    printf("  Proactor             | few     | async        | high\n");
    printf("  Hybrid (M:N)         | M << N  | mixed        | high\n");

    printf("\n  Recommendation:\n");
    printf("    < 100 conns:  thread-per-connection is fine.\n");
    printf("    100-1K:       reactor (single-threaded event loop).\n");
    printf("    1K-10K:       reactor + thread pool.\n");
    printf("    10K+:         multi-reactor + load balancing.\n");

    /* ── Part 4: Lock-free CAS ─────────────────────────────────────── */
    print_sep("Part 4: Lock-Free CAS (Compare-And-Swap)");

    {
        int32_t counter = 42;
        int ok;

        printf("\n  Initial value:\n");
        print_atomic_val("counter", counter);

        /* Successful CAS */
        ok = lf_cas_int32(&counter, 42, 100);
        printf("\n  CAS(counter, 42, 100):  %s\n", ok ? "SUCCESS" : "FAIL");
        print_atomic_val("counter", counter);

        /* Failed CAS */
        ok = lf_cas_int32(&counter, 42, 200);
        printf("\n  CAS(counter, 42, 200): %s\n", ok ? "SUCCESS" : "FAIL");
        print_atomic_val("counter", counter);

        /* Fetch-and-add */
        printf("\n  Fetch-and-add:\n");
        {
            int32_t val = lf_fetch_add_int32(&counter, 50);
            printf("    Fetch-add(50): old=%d\n", val);
            print_atomic_val("counter", counter);
        }
    }

    /* ── Part 5: Pointer CAS ───────────────────────────────────────── */
    print_sep("Part 5: Lock-Free Pointer CAS");

    {
        int a = 10, b = 20;
        void *volatile ptr = &a;

        printf("\n  Initial: ptr → &a (value=%d)\n", a);
        printf("  CAS(ptr, &a, &b): %s\n",
               lf_cas_ptr(&ptr, &a, &b) ? "SUCCESS" : "FAIL");
        printf("  Now: ptr → &b (value=%d)\n", *(int *)ptr);

        printf("  CAS(ptr, &a, &a): %s\n",
               lf_cas_ptr(&ptr, &a, &a) ? "SUCCESS" : "FAIL");
        printf("  Still: ptr → &b\n");
    }

    /* ── Part 6: Memory Ordering ────────────────────────────────────── */
    print_sep("Part 6: Memory Ordering (Acquire/Release Semantics)");

    {
        int32_t shared = 0;

        printf("\n  Memory ordering constraints prevent reordering:\n\n");

        /* Release store */
        printf("  Store release: shared = 99\n");
        lf_store_release_int32(&shared, 99);

        /* Acquire load */
        {
            int32_t val = lf_load_acquire_int32(&shared);
            printf("  Load acquire:  shared = %d\n", val);
        }

        printf("\n  Ordering summary:\n");
        printf("    relaxed:  no ordering guarantees (fastest)\n");
        printf("    acquire:  subsequent ops not reordered before load\n");
        printf("    release:  prior ops not reordered after store\n");
        printf("    acq_rel:  both acquire and release\n");
        printf("    seq_cst:  total global order (safest, slowest)\n");
    }

    /* ── Part 7: Hazard Pointers ───────────────────────────────────── */
    print_sep("Part 7: Hazard Pointers (Safe Memory Reclamation)");

    {
        hp_domain_t dom;
        int data[5] = {10, 20, 30, 40, 50};
        void *volatile shared_ptr = &data[0];

        hp_domain_init(&dom, 4);

        printf("\n  Hazard pointers protect against use-after-free:\n");

        /* Thread 0 protects a reference */
        {
            void *p = hp_protect(&dom, 0, 0, &shared_ptr);
            if (p) {
                printf("  Thread 0 protected ptr → value=%d\n",
                       *(int *)p);
            }
        }

        /* Check if ptr is safe to reclaim */
        printf("\n  After protect, checking reclamation safety:\n");

        {
            void *dummy = malloc(16);
            (void)dummy;
            printf("  (Object can be reclaimed when no HP references it)\n");
        }

        /* Clear protection */
        hp_clear(&dom, 0, 0);
        printf("\n  Thread 0 cleared hazard pointer.\n");

        printf("\n  HP slots: %d per thread, %d threads\n",
               HP_MAX_POINTERS, dom.num_threads);
    }

    /* ── Part 8: RCU (Read-Copy-Update) ─────────────────────────────── */
    print_sep("Part 8: RCU — Read-Copy-Update");

    {
        rcu_domain_t rcu;

        rcu_init(&rcu);

        printf("\n  RCU enables wait-free reads:\n");
        printf("  - Readers never block.\n");
        printf("  - Writers copy, update, then swap pointer.\n");
        printf("  - Old version freed after grace period.\n\n");

        /* Reader critical section */
        printf("  Reader: rcu_read_lock()\n");
        rcu_read_lock(&rcu);
        printf("    ... reading shared data (wait-free) ...\n");
        printf("    reader_count = %d\n", rcu.reader_count);
        rcu_read_unlock(&rcu);
        printf("  Reader: rcu_read_unlock()\n");

        /* Synchronize */
        printf("\n  Writer: rcu_synchronize()\n");
        printf("    (waits for all existing readers to finish)\n");
        rcu_synchronize(&rcu);
        printf("    grace period complete, safe to reclaim old data\n");

        printf("\n  Current generation: %d\n", rcu.current_gen);
    }

    /* ── Part 9: Lock-free Stack Demo ───────────────────────────────── */
    print_sep("Part 9: Lock-free Stack (CAS-based, conceptual)");

    {
        printf("\n  Conceptual lock-free stack push:\n");
        printf("  1. Create new node\n");
        printf("  2. Loop:\n");
        printf("     a. Read current top (hazard pointer protect)\n");
        printf("     b. Set new_node.next = top\n");
        printf("     c. CAS(&top, old_top, new_node)\n");
        printf("     d. If CAS fails, retry\n\n");

        printf("  Conceptual lock-free stack pop:\n");
        printf("  1. Loop:\n");
        printf("     a. Read current top (HP protect)\n");
        printf("     b. If top == NULL, return EMPTY\n");
        printf("     c. Read top->next\n");
        printf("     d. CAS(&top, old_top, next)\n");
        printf("     e. If CAS fails, retry\n");
        printf("     f. Release HP, retire old_top when safe\n\n");

        printf("  ABA problem:\n");
        printf("    Thread A reads top=X (A=1).\n");
        printf("    Thread B pops X, pops Y, pushes X. Top is X again.\n");
        printf("    Thread A's CAS succeeds but linked list is corrupted.\n");
        printf("    Solution: tagged pointers (counter + pointer).\n");
    }

    /* ── Part 10: Memory Barriers ───────────────────────────────────── */
    print_sep("Part 10: Memory Barriers & CPU Relax");

    printf("\n  Full memory fence:\n");
    lf_mfence();
    printf("    mfence executed — all prior stores globally visible.\n");

    printf("\n  Compiler barrier:\n");
    lf_compiler_barrier();
    printf("    compiler_barrier — prevents reordering across this point.\n");

    printf("\n  CPU relax (spin-wait hint):\n");
    for (i = 0; i < 3; i++) {
        lf_cpu_relax();
    }
    printf("    cpu_relax × 3 — PAUSE instruction on x86,\n");
    printf("    reduces power consumption in spin loops.\n");

    /* ── Part 11: Event-Driven Architecture ─────────────────────────── */
    print_sep("Part 11: Event-Driven Architecture Summary");

    printf("\n  Classic Event Loop:\n");
    printf("    while (running) {\n");
    printf("        events = wait_for_events(timeout);\n");
    printf("        for each event in events:\n");
    printf("            dispatch(event.fd, event.type);\n");
    printf("    }\n\n");

    printf("  Event types:\n");
    printf("    EVENT_READ   = 0x01  (data available to read)\n");
    printf("    EVENT_WRITE  = 0x02  (buffer ready for write)\n");
    printf("    EVENT_ERROR  = 0x04  (error condition)\n");
    printf("    EVENT_TIMER  = 0x08  (timer expired)\n");

    /* ── Part 12: Thread-per-connection vs Event-driven ─────────────── */
    print_sep("Part 12: Thread-per-Conn vs Event-driven");

    printf("\n  Resource comparison for 10,000 connections:\n");
    printf("  ─────────────────────────────────────────────────\n");
    printf("  Thread-per-conn:\n");
    printf("    10,000 threads × 8KB stack = ~80 MB just for stacks.\n");
    printf("    Context switch cost: ~1-10 μs per switch.\n");
    printf("    10,000 threads → scheduler overhead significant.\n\n");
    printf("  Event-driven (single-threaded):\n");
    printf("    1 thread × 8KB stack = 8 KB.\n");
    printf("    No context switches for connection handling.\n");
    printf("    Must use non-blocking I/O exclusively.\n\n");
    printf("  Hybrid (N:M model):\n");
    printf("    N worker threads (e.g. N=CPU cores).\n");
    printf("    M connections distributed across workers.\n");
    printf("    Each worker runs its own event loop.\n");
    printf("    OS-level load balancing via SO_REUSEPORT.\n");

    /* ── Part 13: Summary ───────────────────────────────────────────── */
    print_sep("Part 13: C10K Patterns — Quick Reference");

    printf("\n  ┌─────────────────────┬────────────────────────────────────┐\n");
    printf("  │ Pattern             │ When to use                        │\n");
    printf("  ├─────────────────────┼────────────────────────────────────┤\n");
    printf("  │ Event-driven        │ Many idle connections, low CPU     │\n");
    printf("  │ Thread-per-conn     │ Few connections, blocking I/O OK   │\n");
    printf("  │ Reactor             │ Sync non-blocking, medium scale    │\n");
    printf("  │ Proactor            │ Async I/O, high throughput needed  │\n");
    printf("  │ Lock-free structures│ Hot data paths, low contention     │\n");
    printf("  │ RCU                 │ Read-heavy, write-rare data        │\n");
    printf("  │ Hazard pointers     │ Safe reclamation for lock-free DS  │\n");
    printf("  └─────────────────────┴────────────────────────────────────┘\n");

    printf("\n═══════════════════════════════════════════════════════════════\n");
    printf("  Demo complete.\n");
    printf("═══════════════════════════════════════════════════════════════\n");

    return 0;
}
