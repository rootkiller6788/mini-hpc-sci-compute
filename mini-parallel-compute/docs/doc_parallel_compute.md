# Parallel Compute Documentation

## Data & Task Parallelism

### Data Parallelism
Split data across processes/threads; all execute the same operation.

| Pattern | Description | Example |
|---------|------------|---------|
| **Map** | Apply function to each element independently | `A[i] = f(B[i])` |
| **Reduce** | Combine elements via associative operation | `sum(A[0..N])` |
| **Scan** | Prefix sum: output[i] = reduce(input[0..i]) | Cumulative sum |

### Task Parallelism
Different operations on same/different data. Expressed as a DAG.

### Pipeline Parallelism
Stages connected by FIFO queues. Each stage is a thread/process.

### Amdahl's Law
```
speedup ≤ 1 / ((1-p) + p/n)
```
- p: parallel fraction
- n: number of processors
- As n→∞, speedup → 1/(1-p)

### Gustafson's Law
```
S = n + (1-n)*p = n - p*(n-1)
```
- Accounts for scaled problem size
- Large problems scale better

---

## Loop Parallelism

### Dependence Types
| Type | Name | Pattern | Severity |
|------|------|---------|----------|
| RAW | Flow (true) | W→R | Hardest to break |
| WAR | Anti | R→W | Fix with renaming |
| WAW | Output | W→W | Fix with renaming |

### Loop Transformations
| Transform | Purpose |
|-----------|---------|
| Fission | Split independent statement groups |
| Fusion | Merge same-iteration-space loops |
| Interchange | Swap nested loops for stride |

### Parallelism Classes
- **DOALL**: Fully parallel, no cross-iteration dependence
- **DOACROSS**: Pipeline parallel, forward dependences
- **DOPIPE**: Stream parallel, stage-to-stage data flow
- **SEQUENTIAL**: Must run serially

---

## Fork-Join Model

### Thread Pool
Pre-create N workers. Workers block on task queue. Avoids creation overhead.

### Work Stealing
- Each worker has a double-ended queue (deque)
- Owner pushes/pops from **bottom** (LIFO → cache-hot)
- Thieves steal from **top** (FIFO → large tasks)
- Minimizes contention: owner vs thieves touch different ends

### Cilk-style Scheduling
Provably optimal: Tp ≈ T1/P + T∞ (critical path)

---

## Scaling Models

### Strong Scaling
Fixed problem size, increase P. Limited by Amdahl's Law.

### Weak Scaling
Problem size ∝ P. Gustafson's Law applies.

### Metrics
- **Speedup**: S(P) = T(1) / T(P)
- **Efficiency**: E = S(P) / P
- **Karp-Flatt**: e = (1/S - 1/P) / (1 - 1/P)

### Load Imbalance
Execution time variation across workers.
- imbalance_ratio = max_time / min_time
- wasted_fraction = 1 - avg_time / max_time
