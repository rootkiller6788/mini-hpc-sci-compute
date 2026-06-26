#ifndef C10K_PATTERNS_H
#define C10K_PATTERNS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── C10K Concurrency Patterns ──────────────────────────────────────────
 *
 * The C10K problem: how to handle 10,000 concurrent connections.
 *
 * Event-driven:
 *   Single-threaded loop using epoll/kqueue/select.
 *   Non-blocking I/O, callbacks on readiness.
 *   Pros: no thread overhead, simple sync model.
 *   Cons: can't exploit multi-core easily.
 *
 * Thread-per-connection:
 *   One thread per client. Simple programming model.
 *   Cons: high memory overhead, context-switch cost at scale.
 *
 * Reactor Pattern:
 *   Synchronous event demultiplexer + event handlers.
 *   Demultiplexer waits for events, dispatches to registered handlers.
 *   Handlers do non-blocking work and return quickly.
 *
 * Proactor Pattern:
 *   Async I/O operations initiated by the proactor.
 *   Completion events trigger handlers.
 *   OS performs I/O; application handles completed operations.
 *
 * Lock-free Programming:
 *   CAS (compare-and-swap) loops for atomic updates.
 *   Hazard pointers: safe memory reclamation for lock-free structures.
 *   RCU (Read-Copy-Update): wait-free reads, deferred reclamation.
 *
 * Memory Ordering (C11 atomics semantics):
 *   relaxed:        no ordering constraints
 *   acquire:        subsequent reads/writes not reordered before
 *   release:        prior reads/writes not reordered after
 *   acq_rel:        both acquire and release
 *   seq_cst:        total global order (sequential consistency)
 * ──────────────────────────────────────────────────────────────────────── */

/* ── Event types for reactor ──────────────────────────────────────────── */
typedef enum {
    EVENT_NONE  = 0,
    EVENT_READ  = 1 << 0,
    EVENT_WRITE = 1 << 1,
    EVENT_ERROR = 1 << 2,
    EVENT_TIMER = 1 << 3
} event_type_t;

/* Forward declarations */
typedef struct reactor   reactor_t;
typedef struct event_handler event_handler_t;
typedef struct proactor  proactor_t;

/* ── Event handler (callback) interface ────────────────────────────────── */
typedef void (*event_callback)(int fd, event_type_t events, void *user_data);

typedef struct event_handler {
    int             fd;
    event_type_t    interest;  /* events we subscribe to */
    event_callback  callback;
    void           *user_data;
    int             active;
} event_handler_t;

/* ── Reactor (synchronous event demultiplexer) ─────────────────────────── */
#define REACTOR_MAX_FDS 1024

typedef struct reactor {
    event_handler_t handlers[REACTOR_MAX_FDS];
    int             epoll_fd;    /* epoll file descriptor */
    int             running;
    int             num_handlers;
} reactor_t;

int  reactor_init(reactor_t *r);
void reactor_destroy(reactor_t *r);
int  reactor_register(reactor_t *r, int fd, event_type_t interest,
                      event_callback cb, void *user_data);
int  reactor_unregister(reactor_t *r, int fd);
int  reactor_run(reactor_t *r, int timeout_ms);
void reactor_stop(reactor_t *r);

/* ── Proactor (async I/O completion dispatcher) ────────────────────────── */
typedef void (*completion_callback)(void *buffer, size_t bytes, int error,
                                    void *user_data);

typedef struct async_op {
    int                  fd;
    void                *buffer;
    size_t               count;
    int64_t               offset;
    completion_callback  cb;
    void                *user_data;
    int                  in_flight;
} async_op_t;

typedef struct proactor {
    reactor_t    reactor;   /* reuse reactor for completion events */
    int          max_ops;
    int          num_ops;
    async_op_t  *ops;
    int          running;
} proactor_t;

int  proactor_init(proactor_t *p, int max_ops);
void proactor_destroy(proactor_t *p);
int  proactor_read(proactor_t *p, int fd, void *buf, size_t count,
                   completion_callback cb, void *user_data);
int  proactor_write(proactor_t *p, int fd, const void *buf, size_t count,
                    completion_callback cb, void *user_data);
int  proactor_run(proactor_t *p, int timeout_ms);
void proactor_stop(proactor_t *p);

/* ── Lock-free CAS interface ──────────────────────────────────────────── */

/* Atomic CAS on int32_t. Returns 1 if swapped, 0 otherwise. */
int lf_cas_int32(int32_t *ptr, int32_t expected, int32_t desired);

/* Atomic CAS on pointer. Returns 1 if swapped. */
int lf_cas_ptr(void *volatile *ptr, void *expected, void *desired);

/* Atomic fetch-and-add */
int32_t lf_fetch_add_int32(int32_t *ptr, int32_t delta);

/* Atomic load with acquire semantics */
int32_t lf_load_acquire_int32(const int32_t *ptr);

/* Atomic store with release semantics */
void lf_store_release_int32(int32_t *ptr, int32_t value);

/* ── Hazard pointer (safe memory reclamation) ──────────────────────────── */
#define HP_MAX_POINTERS 4
#define HP_MAX_THREADS  64

typedef struct hazard_pointer {
    void *volatile ptr;
} hazard_pointer_t;

typedef struct hp_domain {
    hazard_pointer_t hps[HP_MAX_THREADS][HP_MAX_POINTERS];
    int              num_threads;
} hp_domain_t;

void  hp_domain_init(hp_domain_t *dom, int num_threads);
void *hp_protect(hp_domain_t *dom, int thread_id, int slot,
                 void *volatile *ptr);
void  hp_clear(hp_domain_t *dom, int thread_id, int slot);
void  hp_retire(hp_domain_t *dom, void *ptr,
                void (*reclaim)(void *));

/* ── RCU (Read-Copy-Update) ───────────────────────────────────────────── */

typedef struct rcu_domain {
    int          current_gen;
    int          grace_generation;
    int volatile reader_count;
} rcu_domain_t;

void rcu_init(rcu_domain_t *rcu);
void rcu_read_lock(rcu_domain_t *rcu);
void rcu_read_unlock(rcu_domain_t *rcu);
void rcu_synchronize(rcu_domain_t *rcu);

/* ── Memory ordering helpers ──────────────────────────────────────────── */

/* Full memory fence */
void lf_mfence(void);

/* Compiler barrier (no reordering across this point) */
void lf_compiler_barrier(void);

/* Spin-wait loop hint (PAUSE instruction on x86) */
void lf_cpu_relax(void);

#ifdef __cplusplus
}
#endif

#endif /* C10K_PATTERNS_H */
