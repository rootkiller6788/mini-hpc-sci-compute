# Concurrency Patterns Documentation

## C10K Problem

How to handle **10,000+ concurrent connections** efficiently.

| Pattern | Threads | I/O Model | Scale |
|---------|---------|-----------|-------|
| Thread-per-conn | 1 per conn | Blocking | < 1K |
| Event-driven | 1 | Non-blocking | 10K+ |
| Reactor | Few | Non-blocking | 1K-10K |
| Proactor | Few | Async | 10K+ |
| Hybrid (M:N) | M << N | Mixed | 100K+ |

---

## Reactor Pattern

```
┌──────────────┐    events     ┌──────────────┐
│  Demultiplex │──────────────▶│   Handler    │
│  (epoll)     │               │  (callback)   │
└──────────────┘               └──────────────┘
```

1. Register FD + interest + callback
2. Event loop waits via epoll/select
3. On readiness, dispatch to handler
4. Handler does non-blocking work, returns quickly

## Proactor Pattern

```
┌──────────────┐   async op    ┌──────────────┐
│   Proactor   │──────────────▶│      OS      │
│              │◀──────────────│  (I/O done)  │
│  Completion  │  completion   │              │
│   Handler    │               │              │
└──────────────┘               └──────────────┘
```

1. Application initiates async I/O
2. OS performs I/O in background
3. Completion event fires handler

---

## Lock-Free Programming

### CAS (Compare-And-Swap)
```c
int cas(int *ptr, int expected, int desired) {
    if (*ptr == expected) { *ptr = desired; return 1; }
    return 0;
}
```
Used for lock-free stacks, queues, counters.

### ABA Problem
Thread A reads A. Thread B modifies A→B→A. Thread A's CAS succeeds incorrectly.
**Solution**: Tagged pointers (counter + pointer).

### Hazard Pointers
Safe memory reclamation for lock-free data structures.
- Each thread publishes the pointer it's using
- Before freeing, check no thread holds a reference
- Retire only when all threads have moved past

### RCU (Read-Copy-Update)
- **Readers**: Never block (wait-free)
- **Writers**: Copy → Update → Swap → Wait grace period → Free old
- Best for read-heavy, write-rare data

---

## Memory Ordering (C11-style)

| Ordering | Description | Performance |
|----------|-------------|-------------|
| `relaxed` | No ordering | Fastest |
| `acquire` | Load: subsequent ops stay after | Fast |
| `release` | Store: prior ops stay before | Fast |
| `acq_rel` | Both acquire + release | Medium |
| `seq_cst` | Total global order | Slowest |

### Fences
- **mfence**: Full memory barrier (all prior stores visible)
- **compiler_barrier**: Prevents compiler reordering (but not CPU)
- **cpu_relax**: PAUSE hint for spin loops (x86)

---

## Choosing a Pattern

| Scenario | Pattern |
|----------|---------|
| Few conns, simple code | Thread-per-connection |
| Many idle conns | Event-driven |
| Moderate scale, sync I/O | Reactor |
| High throughput, async | Proactor |
| Hot data paths | Lock-free structures |
| Read-heavy shared data | RCU |
| Safe memory in lock-free | Hazard pointers |
