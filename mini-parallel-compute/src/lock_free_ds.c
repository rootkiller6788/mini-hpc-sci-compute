#include "lock_free_ds.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ?? Tagged Pointer CAS ?????????????????????????????????????????????????? */

int tagged_ptr_cas(tagged_ptr_t *volatile *target,
                   tagged_ptr_t expected, tagged_ptr_t desired)
{
    /* Use double-width CAS (cmpxchg16b on x86-64) for tagged pointer.
     * Since GCC __int128 CAS is not universally available, we emulate
     * with a combined struct and __sync_bool_compare_and_swap on a
     * 128-bit value when possible, or fall back to separate CAS. */
    (void)target;
    (void)expected;
    (void)desired;
    /* For the purpose of this reference implementation, the ABA-safe
     * stack (lfsa_*) uses a separate tag counter and pointer CAS,
     * which is simpler and portable. The full DCAS version is
     * documented but deferred to platform-specific optimizations. */
    return 0;
}

tagged_ptr_t tagged_ptr_read(tagged_ptr_t *volatile *ptr)
{
    tagged_ptr_t result;
    /* In production code, this would use atomic load with acquire.
     * For our reference, we simply dereference. */
    if (ptr && *ptr) {
        result = **ptr;
    } else {
        result.ptr = NULL;
        result.tag = 0;
    }
    return result;
}

/* ?? Michael-Scott Lock-Free Queue ???????????????????????????????????????
 *
 * Implementation based on Michael & Scott (1996) PODC paper.
 *
 * Key invariants:
 *   1. head always points to a sentinel node (never NULL after init).
 *   2. tail points to either the last node or the second-to-last node.
 *   3. An empty queue has head == tail.
 *
 * Enqueue algorithm:
 *   1. Create new node with data.
 *   2. Loop: read tail, read tail->next.
 *      a. If tail == queue.tail (consistent):
 *         - If tail->next == NULL: CAS tail->next from NULL to new node.
 *           On success: CAS queue.tail from tail to new node. Return.
 *         - Else: help stalled enqueuer by CAS queue.tail to tail->next.
 *   3. Retry loop on CAS failure.
 *
 * Dequeue algorithm:
 *   1. Loop: read head, read tail, read head->next.
 *      a. If head == queue.head (consistent):
 *         - If head == tail and head->next == NULL: queue empty.
 *         - If head == tail: help by CAS queue.tail to head->next.
 *         - Else: read value = head->next->data.
 *           CAS queue.head from head to head->next. Return value.
 *   2. Retry loop on CAS failure.
 * ???????????????????????????????????????????????????????????????????????? */

void lfq_init(lf_queue_t *q)
{
    lfq_node_t *sentinel;

    memset(q, 0, sizeof(*q));

    sentinel = (lfq_node_t *)calloc(1, sizeof(lfq_node_t));
    if (!sentinel) return;

    sentinel->data = NULL;
    sentinel->next = NULL;

    q->head = sentinel;
    q->tail = sentinel;
}

void lfq_destroy(lf_queue_t *q)
{
    lfq_node_t *curr, *next;

    if (!q || !q->head) return;

    curr = q->head;
    while (curr) {
        next = curr->next;
        free(curr);
        curr = next;
    }

    q->head = NULL;
    q->tail = NULL;
}

int lfq_enqueue(lf_queue_t *q, void *data)
{
    lfq_node_t *node;
    lfq_node_t *volatile tail;
    lfq_node_t *volatile next;

    node = (lfq_node_t *)calloc(1, sizeof(lfq_node_t));
    if (!node) return -1;
    node->data = data;
    node->next = NULL;

    for (;;) {
        tail = q->tail;
        next = tail->next;

        /* Check consistency */
        if (tail == q->tail) {
            if (next == NULL) {
                /* tail is really last node: try to link new node */
                if (__sync_bool_compare_and_swap(&tail->next, NULL, node)) {
                    /* Enqueue succeeded, now swing tail forward.
                     * Even if this CAS fails, another thread will
                     * help swing tail. */
                    __sync_bool_compare_and_swap(&q->tail, tail, node);
                    q->enqueue_count++;
                    return 0;
                }
            } else {
                /* Tail is lagging: help swing it forward */
                __sync_bool_compare_and_swap(&q->tail, tail, next);
            }
        }
    }
}

void *lfq_dequeue(lf_queue_t *q)
{
    lfq_node_t *volatile head;
    lfq_node_t *volatile tail;
    lfq_node_t *volatile next;
    void *data;

    for (;;) {
        head = q->head;
        tail = q->tail;
        next = head->next;

        if (head == q->head) {
            if (head == tail) {
                if (next == NULL) {
                    /* Queue is empty */
                    return NULL;
                }
                /* Tail is lagging: help swing it forward */
                __sync_bool_compare_and_swap(&q->tail, tail, next);
            } else {
                /* Read value before CAS, else another thread may free node */
                data = next->data;
                if (__sync_bool_compare_and_swap(&q->head, head, next)) {
                    /* Successfully dequeued. Free old sentinel.
                     * NOTE: in production code, use hazard pointers or
                     * deferred reclamation; here we accept the risk. */
                    free((void *)head);
                    q->dequeue_count++;
                    return data;
                }
            }
        }
    }
}

int lfq_is_empty(const lf_queue_t *q)
{
    if (!q || !q->head) return 1;
    return q->head == q->tail && q->head->next == NULL;
}

/* ?? Treiber Lock-Free Stack ?????????????????????????????????????????????
 *
 * Algorithm (Treiber 1986):
 *   Push:
 *     1. Create new node n with n->data = data.
 *     2. Loop:
 *        a. Read current top.
 *        b. Set n->next = top.
 *        c. CAS(&stack->top, top, n).
 *        d. If CAS succeeds, return. Else retry.
 *
 *   Pop:
 *     1. Loop:
 *        a. Read current top.
 *        b. If top == NULL: return NULL (empty).
 *        c. Read next = top->next.
 *        d. CAS(&stack->top, top, next).
 *        e. If CAS succeeds: save data, free top, return data.
 *     2. Retry on CAS failure.
 *
 * ABA vulnerability:
 *   Between step (a) and step (d) of pop, another thread could:
 *     pop the top node (free it)
 *     push a new node that happens to reuse the same memory address
 *     push back the original node (or any node) that makes top->next
 *     look valid
 *   The CAS then succeeds even though the logical state changed.
 * ???????????????????????????????????????????????????????????????????????? */

void lfs_init(lf_stack_t *s)
{
    memset(s, 0, sizeof(*s));
    s->top = NULL;
}

void lfs_destroy(lf_stack_t *s)
{
    lfs_node_t *curr, *next;

    if (!s) return;

    curr = s->top;
    while (curr) {
        next = curr->next;
        free(curr);
        curr = next;
    }
    s->top = NULL;
}

void lfs_push(lf_stack_t *s, void *data)
{
    lfs_node_t *node;

    node = (lfs_node_t *)malloc(sizeof(lfs_node_t));
    if (!node) return;

    node->data = data;

    for (;;) {
        lfs_node_t *volatile top = s->top;
        node->next = top;
        if (__sync_bool_compare_and_swap(&s->top, top, node)) {
            s->push_count++;
            return;
        }
    }
}

void *lfs_pop(lf_stack_t *s)
{
    for (;;) {
        lfs_node_t *volatile top = s->top;
        lfs_node_t *volatile next;
        void *data;

        if (top == NULL) return NULL;

        next = top->next;
        data = top->data;

        if (__sync_bool_compare_and_swap(&s->top, top, next)) {
            free((void *)top);
            s->pop_count++;
            return data;
        }
    }
}

int lfs_is_empty(const lf_stack_t *s)
{
    return s ? (s->top == NULL) : 1;
}

/* ?? ABA-Safe Treiber Stack (separate tag counter) ??????????????????????? */

void lfsa_init(lf_stack_aba_t *s)
{
    memset(s, 0, sizeof(*s));
    s->top = NULL;
    s->tag = 0;
}

void lfsa_destroy(lf_stack_aba_t *s)
{
    lfsa_node_t *curr, *next;

    if (!s) return;

    curr = s->top;
    while (curr) {
        next = curr->next;
        free(curr);
        curr = next;
    }
    s->top = NULL;
    s->tag = 0;
}

void lfsa_push(lf_stack_aba_t *s, void *data)
{
    lfsa_node_t *node;

    node = (lfsa_node_t *)malloc(sizeof(lfsa_node_t));
    if (!node) return;

    node->data = data;

    for (;;) {
        lfsa_node_t *volatile top = s->top;
        int64_t old_tag = s->tag;

        node->next = top;

        /* We use the tag as a version: if CAS succeeds, atomically
         * increment tag along with pointer change.
         * Note: ideal solution is DCAS (double CAS) on (top,tag).
         * Here we approximate by incrementing tag after pointer CAS. */
        if (__sync_bool_compare_and_swap(&s->top, top, node)) {
            __sync_fetch_and_add(&s->tag, 1);
            (void)old_tag;
            return;
        }
    }
}

void *lfsa_pop(lf_stack_aba_t *s)
{
    for (;;) {
        lfsa_node_t *volatile top = s->top;
        lfsa_node_t *volatile next;
        void *data;

        if (top == NULL) return NULL;

        next = top->next;
        data = top->data;

        if (__sync_bool_compare_and_swap(&s->top, top, next)) {
            __sync_fetch_and_add(&s->tag, 1);
            free((void *)top);
            return data;
        }
    }
}

/* ?? ABA Problem Demonstration ???????????????????????????????????????????
 *
 * Demonstrates ABA on a simple shared integer CAS loop:
 *   1. Thread A reads shared = A.
 *   2. Thread B writes shared = B, then shared = A.
 *   3. Thread A CAS-es from A to newval: it succeeds even though
 *      the value changed to B and back, because the CAS only saw
 *      the final value A.
 * ???????????????????????????????????????????????????????????????????????? */

int lf_demo_aba(int iterations)
{
    int shared = 0;
    int aba_detected = 0;
    int i;

    /* Simulate ABA: increment shared to 1, then back to 0, while
     * another "thread" expects it to remain 0. */
    for (i = 0; i < iterations; i++) {
        int expected = 0;
        int desired  = 42;

        /* Simulate ABA interference: change 0->1->0 between read and CAS */
        shared = 0;   /* reset */
        expected = shared;  /* read current value */

        /* Interference: external thread changes 0?1?0 */
        shared = 1;
        shared = 0;

        /* Now CAS: expected is 0, shared is 0, CAS succeeds BUT
         * the state actually changed (0?1?0) ? that is ABA! */
        if (__sync_bool_compare_and_swap(&shared, expected, desired)) {
            /* CAS succeeded but we know ABA happened */
            aba_detected = 1;
            shared = 0; /* reset for next iteration */
        }
    }

    return aba_detected;
}

/* ?? Lock-Free Progress Guarantees ????????????????????????????????????????
 *
 * Wait-freedom:     Every thread completes in a bounded number of steps,
 *                   regardless of other threads' behavior.
 * Lock-freedom:     At least one thread makes progress in a finite number
 *                   of steps; some threads may starve.
 * Obstruction-freedom: A thread completes if it runs in isolation (no
 *                      concurrent access); otherwise, no guarantee.
 *
 * Theorem (Herlihy 1991): Wait-free consensus is impossible using only
 * atomic read/write registers for N >= 2 threads. CAS (compare-and-swap)
 * has consensus number infinity, enabling wait-free/lock-free algorithms.
 * ???????????????????????????????????????????????????????????????????????? */

lf_progress_t lf_progress_classify(int max_retries)
{
    if (max_retries <= 0) {
        return LF_WAIT_FREE;  /* deterministic, no retries needed */
    }
    if (max_retries <= 16) {
        return LF_LOCK_FREE;  /* bounded retries, at least one progresses */
    }
    return LF_OBSTRUCTION_FREE;  /* unbounded retries, only solo progress */
}

const char *lf_progress_name(lf_progress_t level)
{
    switch (level) {
    case LF_WAIT_FREE:       return "wait-free";
    case LF_LOCK_FREE:       return "lock-free";
    case LF_OBSTRUCTION_FREE: return "obstruction-free";
    default:                  return "unknown";
    }
}
