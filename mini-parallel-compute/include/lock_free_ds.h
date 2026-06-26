#ifndef LOCK_FREE_DS_H
#define LOCK_FREE_DS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ?? Lock-Free Data Structures ?????????????????????????????????????????????
 *
 * Lock-freedom guarantees that at least one thread makes progress in a
 * finite number of steps, even if other threads are suspended or fail.
 * This is stronger than obstruction-freedom (progress if running alone)
 * but weaker than wait-freedom (all threads guaranteed progress in
 * bounded steps).  (Herlihy & Shavit, "The Art of Multiprocessor
 * Programming", 2008/2012).
 *
 * Michael-Scott Queue (PODC 1996):
 *   Lock-free FIFO queue using two atomic pointers (head, tail) and
 *   CAS-based enqueue/dequeue. Enqueue appends a new node and swings
 *   tail; dequeue advances head. Both operations are lock-free.
 *   Complexity: O(1) expected per operation.
 *
 * Treiber Stack (IBM Tech Report 1986):
 *   Lock-free LIFO stack. Push CAS-s the top pointer. Pop CAS-s top
 *   to top->next. Simple and efficient, but suffers from the ABA problem
 *   (a node can be popped, freed, reallocated, and pushed back, causing
 *   CAS to succeed incorrectly).  Solution: tagged pointers (version
 *   counter in spare bits of pointer) or hazard pointers for safe memory
 *   reclamation.
 *
 * ABA Problem:
 *   Thread A reads value V from shared location. Thread B changes V?W?V.
 *   Thread A's CAS succeeds, thinking nothing changed, but the state
 *   actually transitioned through W. For pointers: node removed and
 *   reinserted at the same address. Tagged pointers append a version
 *   counter to the pointer value; CAS checks both address and counter.
 *
 * Elimination-Backoff (Hendler, Shavit, Yerushalmi SPAA 2004):
 *   Combines a lock-free stack with an elimination array. Push and pop
 *   operations that meet in the elimination array cancel each other out
 *   without touching the shared stack, reducing contention.
 * ???????????????????????????????????????????????????????????????????????? */

/* ?? Tagged pointer (ABA-safe) ??????????????????????????????????????????? */
typedef struct {
    void   *ptr;
    int64_t tag;
} tagged_ptr_t;

/**
 * tagged_ptr_cas ? compare-and-swap on a tagged pointer.
 * Returns 1 if (expected_ptr, expected_tag) matches and swap succeeds.
 */
int tagged_ptr_cas(tagged_ptr_t *volatile *target,
                   tagged_ptr_t expected, tagged_ptr_t desired);

/**
 * tagged_ptr_read ? atomic read of tagged pointer with acquire semantics.
 */
tagged_ptr_t tagged_ptr_read(tagged_ptr_t *volatile *ptr);

/* ?? Michael-Scott Lock-Free Queue ???????????????????????????????????????? */

typedef struct lfq_node {
    void            *data;
    struct lfq_node *volatile next;
} lfq_node_t;

typedef struct {
    lfq_node_t *volatile head;
    lfq_node_t *volatile tail;
    int64_t     enqueue_count;  /* statistics */
    int64_t     dequeue_count;
} lf_queue_t;

/**
 * lfq_init ? initialize a Michael-Scott lock-free queue.
 * Creates a sentinel (dummy) node so head and tail are never NULL.
 * Reference: M. Michael & M. Scott (1996), "Simple, Fast, and Practical
 * Non-Blocking and Blocking Concurrent Queue Algorithms", PODC.
 */
void lfq_init(lf_queue_t *q);

/**
 * lfq_destroy ? free all remaining nodes in the queue.
 * NOT thread-safe; call only when no threads access the queue.
 */
void lfq_destroy(lf_queue_t *q);

/**
 * lfq_enqueue ? lock-free enqueue. Appends data to tail.
 * Complexity: O(1) expected; CAS-retry loop on tail contention.
 * @return 0 on success, -1 on allocation failure.
 */
int lfq_enqueue(lf_queue_t *q, void *data);

/**
 * lfq_dequeue ? lock-free dequeue. Removes and returns head->data.
 * Returns NULL if queue is empty.
 * Complexity: O(1) expected; CAS-retry loop on head contention.
 */
void *lfq_dequeue(lf_queue_t *q);

/**
 * lfq_is_empty ? check if queue is empty (head == tail).
 */
int lfq_is_empty(const lf_queue_t *q);

/* ?? Treiber Lock-Free Stack ????????????????????????????????????????????? */

typedef struct lfs_node {
    void            *data;
    struct lfs_node *volatile next;
} lfs_node_t;

typedef struct {
    lfs_node_t *volatile top;
    int64_t     push_count;
    int64_t     pop_count;
} lf_stack_t;

/**
 * lfs_init ? initialize a Treiber lock-free stack.
 * Reference: R. Treiber (1986), "Systems Programming: Coping with
 * Parallelism", IBM Research Report RJ 5118.
 */
void lfs_init(lf_stack_t *s);

/**
 * lfs_destroy ? free all remaining nodes.
 * NOT thread-safe.
 */
void lfs_destroy(lf_stack_t *s);

/**
 * lfs_push ? lock-free push onto stack top.
 * Complexity: O(1); CAS-retry loop.
 */
void lfs_push(lf_stack_t *s, void *data);

/**
 * lfs_pop ? lock-free pop from stack top.
 * Returns NULL if stack is empty.
 * Complexity: O(1); CAS-retry loop.
 */
void *lfs_pop(lf_stack_t *s);

/**
 * lfs_is_empty ? check if stack is empty.
 */
int lfs_is_empty(const lf_stack_t *s);

/* ?? ABA-Safe Treiber Stack (tagged pointers) ???????????????????????????? */

typedef struct lfsa_node {
    void             *data;
    struct lfsa_node *next;
} lfsa_node_t;

typedef struct {
    lfsa_node_t *volatile top;
    int64_t     volatile tag;
} lf_stack_aba_t;

/**
 * lfsa_init ? initialize ABA-safe lock-free stack.
 * Uses a separate tag counter to avoid ABA.
 */
void lfsa_init(lf_stack_aba_t *s);

/**
 * lfsa_destroy ? free all remaining nodes.
 */
void lfsa_destroy(lf_stack_aba_t *s);

/**
 * lfsa_push ? ABA-safe push.
 */
void lfsa_push(lf_stack_aba_t *s, void *data);

/**
 * lfsa_pop ? ABA-safe pop.
 * @return data pointer or NULL if empty.
 */
void *lfsa_pop(lf_stack_aba_t *s);

/* ?? ABA Problem Demonstration ??????????????????????????????????????????? */

/**
 * lf_demo_aba ? demonstrate the ABA problem with a simple CAS loop.
 * Shows how a value can change A?B?A and a CAS still succeeds,
 * potentially corrupting the data structure.
 * @param iterations number of iterations to demonstrate
 * @return 1 if ABA interference was detected, 0 otherwise
 */
int lf_demo_aba(int iterations);

/* ?? Lock-Free Progress Guarantees ??????????????????????????????????????? */

typedef enum {
    LF_WAIT_FREE      = 0, /* all threads progress in bounded steps */
    LF_LOCK_FREE      = 1, /* at least one thread progresses */
    LF_OBSTRUCTION_FREE = 2 /* progress if running solo */
} lf_progress_t;

/**
 * lf_progress_classify ? classify a data structure based on its
 * worst-case per-operation CAS retry bound.
 * @param max_retries maximum CAS retries per operation (theoretical bound)
 * @return progress guarantee level
 */
lf_progress_t lf_progress_classify(int max_retries);

/**
 * lf_progress_name ? human-readable name of progress guarantee.
 */
const char *lf_progress_name(lf_progress_t level);

#ifdef __cplusplus
}
#endif

#endif /* LOCK_FREE_DS_H */
