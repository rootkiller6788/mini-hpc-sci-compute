#include "c10k_patterns.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef __linux__
#include <sys/epoll.h>
#include <unistd.h>
#endif

/* ── Reactor ─────────────────────────────────────────────────────────── */

int reactor_init(reactor_t *r)
{
    memset(r, 0, sizeof(*r));
#ifdef __linux__
    r->epoll_fd = epoll_create1(0);
    if (r->epoll_fd < 0) return -1;
#else
    r->epoll_fd = -1;
#endif
    r->running = 0;
    return 0;
}

void reactor_destroy(reactor_t *r)
{
#ifdef __linux__
    if (r->epoll_fd >= 0) {
        close(r->epoll_fd);
        r->epoll_fd = -1;
    }
#endif
    r->running = 0;
}

int reactor_register(reactor_t *r, int fd, event_type_t interest,
                     event_callback cb, void *user_data)
{
#ifdef __linux__
    struct epoll_event ev;
    int op;

    if (fd < 0 || fd >= REACTOR_MAX_FDS) return -1;
    if (r->handlers[fd].active) {
        op = EPOLL_CTL_MOD;
    } else {
        op = EPOLL_CTL_ADD;
    }

    r->handlers[fd].fd        = fd;
    r->handlers[fd].interest  = interest;
    r->handlers[fd].callback  = cb;
    r->handlers[fd].user_data = user_data;
    r->handlers[fd].active    = 1;
    r->num_handlers++;

    memset(&ev, 0, sizeof(ev));
    ev.events = 0;
    if (interest & EVENT_READ)  ev.events |= EPOLLIN;
    if (interest & EVENT_WRITE) ev.events |= EPOLLOUT;
    if (interest & EVENT_ERROR) ev.events |= EPOLLERR;
    ev.data.fd = fd;

    if (epoll_ctl(r->epoll_fd, op, fd, &ev) < 0) return -1;
    return 0;
#else
    (void)r; (void)fd; (void)interest; (void)cb; (void)user_data;
    return -1;
#endif
}

int reactor_unregister(reactor_t *r, int fd)
{
#ifdef __linux__
    if (fd < 0 || fd >= REACTOR_MAX_FDS) return -1;
    if (!r->handlers[fd].active) return -1;

    epoll_ctl(r->epoll_fd, EPOLL_CTL_DEL, fd, NULL);
    memset(&r->handlers[fd], 0, sizeof(r->handlers[fd]));
    r->num_handlers--;
    return 0;
#else
    (void)r; (void)fd;
    return -1;
#endif
}

int reactor_run(reactor_t *r, int timeout_ms)
{
#ifdef __linux__
    struct epoll_event events[64];
    int nfds, i;

    r->running = 1;

    while (r->running) {
        nfds = epoll_wait(r->epoll_fd, events, 64, timeout_ms);
        if (nfds < 0) break;

        for (i = 0; i < nfds; i++) {
            int fd = events[i].data.fd;
            event_type_t type = EVENT_NONE;

            if (events[i].events & EPOLLIN)  type |= EVENT_READ;
            if (events[i].events & EPOLLOUT) type |= EVENT_WRITE;
            if (events[i].events & (EPOLLERR | EPOLLHUP)) type |= EVENT_ERROR;

            if (fd >= 0 && fd < REACTOR_MAX_FDS && r->handlers[fd].active) {
                r->handlers[fd].callback(fd, type, r->handlers[fd].user_data);
            }
        }
    }
    return 0;
#else
    (void)r; (void)timeout_ms;
    return -1;
#endif
}

void reactor_stop(reactor_t *r)
{
    r->running = 0;
}

/* ── Proactor ─────────────────────────────────────────────────────────── */

int proactor_init(proactor_t *p, int max_ops)
{
    memset(p, 0, sizeof(*p));
    p->max_ops = max_ops;
    p->ops = (async_op_t *)calloc((size_t)max_ops, sizeof(async_op_t));
    if (!p->ops) return -1;
    reactor_init(&p->reactor);
    p->running = 1;
    return 0;
}

void proactor_destroy(proactor_t *p)
{
    reactor_destroy(&p->reactor);
    free(p->ops);
    p->ops = NULL;
    p->running = 0;
}

int proactor_read(proactor_t *p, int fd, void *buf, size_t count,
                  completion_callback cb, void *user_data)
{
    if (p->num_ops >= p->max_ops) return -1;

    {
        async_op_t *op = &p->ops[p->num_ops++];
        op->fd        = fd;
        op->buffer    = buf;
        op->count     = count;
        op->offset    = 0;
        op->cb        = cb;
        op->user_data = user_data;
        op->in_flight = 1;
    }
    return 0;
}

int proactor_write(proactor_t *p, int fd, const void *buf, size_t count,
                   completion_callback cb, void *user_data)
{
    if (p->num_ops >= p->max_ops) return -1;

    {
        async_op_t *op = &p->ops[p->num_ops++];
        op->fd        = fd;
        op->buffer    = (void *)buf;
        op->count     = count;
        op->offset    = 0;
        op->cb        = cb;
        op->user_data = user_data;
        op->in_flight = 1;
    }
    return 0;
}

int proactor_run(proactor_t *p, int timeout_ms)
{
    return reactor_run(&p->reactor, timeout_ms);
}

void proactor_stop(proactor_t *p)
{
    reactor_stop(&p->reactor);
    p->running = 0;
}

/* ── Lock-free CAS ────────────────────────────────────────────────────── */

#ifdef __GNUC__

int lf_cas_int32(int32_t *ptr, int32_t expected, int32_t desired)
{
    return __sync_bool_compare_and_swap(ptr, expected, desired);
}

int lf_cas_ptr(void *volatile *ptr, void *expected, void *desired)
{
    return __sync_bool_compare_and_swap(ptr, expected, desired) ? 1 : 0;
}

int32_t lf_fetch_add_int32(int32_t *ptr, int32_t delta)
{
    return __sync_fetch_and_add(ptr, delta);
}

int32_t lf_load_acquire_int32(const int32_t *ptr)
{
    int32_t val = *ptr;
    __sync_synchronize(); /* full barrier — conservative acquire */
    return val;
}

void lf_store_release_int32(int32_t *ptr, int32_t value)
{
    __sync_synchronize();
    *ptr = value;
}

void lf_mfence(void)
{
    __sync_synchronize();
}

void lf_compiler_barrier(void)
{
    __asm__ __volatile__("" ::: "memory");
}

void lf_cpu_relax(void)
{
    __asm__ __volatile__("pause" ::: "memory");
}

#else

/* Fallback implementations without atomics */
int lf_cas_int32(int32_t *ptr, int32_t expected, int32_t desired)
{
    if (*ptr == expected) { *ptr = desired; return 1; }
    return 0;
}

int lf_cas_ptr(void *volatile *ptr, void *expected, void *desired)
{
    if (*ptr == expected) { *ptr = desired; return 1; }
    return 0;
}

int32_t lf_fetch_add_int32(int32_t *ptr, int32_t delta)
{
    int32_t old = *ptr;
    *ptr += delta;
    return old;
}

int32_t lf_load_acquire_int32(const int32_t *ptr) { return *ptr; }
void lf_store_release_int32(int32_t *ptr, int32_t value) { *ptr = value; }
void lf_mfence(void) {}
void lf_compiler_barrier(void) {}
void lf_cpu_relax(void) {}

#endif

/* ── Hazard pointer domain ────────────────────────────────────────────── */

void hp_domain_init(hp_domain_t *dom, int num_threads)
{
    memset(dom, 0, sizeof(*dom));
    if (num_threads > HP_MAX_THREADS) num_threads = HP_MAX_THREADS;
    dom->num_threads = num_threads;
}

void *hp_protect(hp_domain_t *dom, int thread_id, int slot,
                 void *volatile *ptr)
{
    void *p;

    if (thread_id < 0 || thread_id >= dom->num_threads) return NULL;
    if (slot < 0 || slot >= HP_MAX_POINTERS) return NULL;

    do {
        p = *ptr;
        dom->hps[thread_id][slot].ptr = p;
        lf_mfence();
    } while (p != *ptr);

    return p;
}

void hp_clear(hp_domain_t *dom, int thread_id, int slot)
{
    if (thread_id >= 0 && thread_id < dom->num_threads &&
        slot >= 0 && slot < HP_MAX_POINTERS) {
        dom->hps[thread_id][slot].ptr = NULL;
    }
}

void hp_retire(hp_domain_t *dom, void *ptr,
               void (*reclaim)(void *))
{
    int i, j;
    int safe;

    if (!ptr || !reclaim) return;

    /* Check if any thread holds a hazard pointer to this object */
    safe = 1;
    for (i = 0; i < dom->num_threads && safe; i++) {
        for (j = 0; j < HP_MAX_POINTERS; j++) {
            if (dom->hps[i][j].ptr == ptr) {
                safe = 0;
                break;
            }
        }
    }

    if (safe) {
        reclaim(ptr);
    }
    /* else: defer — in real impl, add to retire list for later check */
}

/* ── RCU ──────────────────────────────────────────────────────────────── */

void rcu_init(rcu_domain_t *rcu)
{
    memset(rcu, 0, sizeof(*rcu));
    rcu->current_gen = 0;
    rcu->grace_generation = 0;
    rcu->reader_count = 0;
}

void rcu_read_lock(rcu_domain_t *rcu)
{
    lf_fetch_add_int32((int32_t *)&rcu->reader_count, 1);
    lf_compiler_barrier();
}

void rcu_read_unlock(rcu_domain_t *rcu)
{
    lf_compiler_barrier();
    lf_fetch_add_int32((int32_t *)&rcu->reader_count, -1);
}

void rcu_synchronize(rcu_domain_t *rcu)
{
    int gen;
    (void)gen;

    /* Wait for all existing readers to finish */
    {
        int spin_count = 0;
        while (rcu->reader_count > 0 && spin_count < 1000000) {
            lf_cpu_relax();
            spin_count++;
        }
    }

    /* Advance grace period generation */
    rcu->grace_generation++;
    rcu->current_gen = rcu->grace_generation;
}
