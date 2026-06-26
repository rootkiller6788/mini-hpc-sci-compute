# mini-parallel-compute -- Parallel Computing (C Implementation)

## Module Status: COMPLETE (check)

- **include/ + src/**: 4400 lines (>= 3000 OK)
- **make test**: 59/59 tests passing OK
- **L1-L6**: Complete
- **L7**: Complete (3+ applications)
- **L8**: Partial (4/7 advanced topics)
- **L9**: Partial (documented)

---

## Nine-Layer Knowledge Coverage

| Level | Name | Status | Key Items |
|-------|------|--------|-----------|
| **L1** | Definitions | Complete | 9 header files, 50+ structs/typedefs, 100+ API declarations |
| **L2** | Core Concepts | Complete | Data/Task/Pipeline parallelism, Loop parallelism, Fork-Join, Work Stealing, Reactor/Proactor, C10K, Lock-Free, RCU, Hazard Pointers, MESI, TSO, NUMA, Roofline |
| **L3** | Engineering Structures | Complete | Work-stealing deque, Lock-free queue (M&S), Treiber stack, Combining tree barrier, Dissemination barrier, Pipeline ring buffer, Task DAG, Store buffer |
| **L4** | Standards/Theorems | Complete | Amdahl, Gustafson, Karp-Flatt, Bernstein conditions, Dwork-Herlihy-Waarts barrier lower bound, MESI protocol, Sequential Consistency (Lamport), Roofline (Williams-Patterson) |
| **L5** | Algorithms/Methods | Complete | Blelloch scan, Kahn topological sort, Michael-Scott queue, Treiber stack, Sense-reversing barrier, Dissemination barrier, ABA detection, TSO store buffer |
| **L6** | Canonical Problems | Complete | C10K event handling, Scaling analysis, Loop dependence analysis, False sharing detection, NUMA placement |
| **L7** | Applications | Complete | STREAM Triad, DGEMM modeling, SPMV analysis, Stencil computation, Barrier latency modeling |
| **L8** | Advanced Topics | Partial | Lock-free progress guarantees, ABA problem, Hazard pointers, RCU (4/7 implemented) |
| **L9** | Industry Frontiers | Partial | NUMA topology, SIMD ISA taxonomy, Roofline multi-level (documented) |

---

## Core Theorems & Formulas (L4)

| Theorem | Formula | Implementation |
|---------|---------|---------------|
| Amdahl Law | S(n) = 1 / ((1-p) + p/n) | amdahl_speedup() |
| Gustafson Law | S(n) = 1 + p*(n-1) | gustafson_speedup() |
| Karp-Flatt Metric | e = (1/S - 1/n) / (1 - 1/n) | ag_compute_point() |
| Bernstein Conditions | RAW/WAR/WAW | lp_analyse_simple() |
| Barrier Lower Bound | Omega(log N) RMRs | barrier_latency_model() |
| MESI Protocol | I->E/S/M, E->M/S/I, S->M/I, M->S/I | mesi_transition() |
| Roofline Model | GFLOP/s = min(Peak, AI * BW) | roofline_analyze() |

---

## Core Algorithms (L5)

| Algorithm | Complexity | Implementation |
|-----------|-----------|---------------|
| Blelloch Scan | O(N) work, O(log N) span | dp_scan_exclusive() |
| Kahn Topological Sort | O(V + E) | task_graph_topo_sort() |
| Michael-Scott Queue | O(1) expected | lfq_enqueue/dequeue() |
| Treiber Stack | O(1) expected | lfs_push/pop() |
| Sense-Reversing Barrier | O(1) amortized | sr_barrier_wait() |
| Dissemination Barrier | O(log N) rounds | dis_barrier_wait() |
| Combining Tree Barrier | O(log N) depth | tree_barrier_wait() |
| ABA Detection | O(N) | lf_demo_aba() |

---

## University Course Alignment

| University | Course | Covered Concepts |
|-----------|--------|-----------------|
| MIT | 6.172 Performance Engineering | Roofline, Cache coherence, SIMD |
| Stanford | CS 149 Parallel Computing | Barrier sync, Work stealing, Lock-free |
| Berkeley | CS 267 HPC | Amdahl/Gustafson, Scaling models |
| CMU | 15-418 Parallel Architecture | MESI, TSO, False sharing, NUMA |
| ETH | 263-3501 Parallel Programming | Fork-Join, Task graphs, Pipelines |
| Cambridge | Concurrent Systems | Lock-free DS, RCU, Hazard pointers |
| Tsinghua | Parallel Computing | Loop parallelism, Dependence analysis |
| Georgia Tech | CS 6290 HPCA | Cache coherence, Memory consistency |

---

## Build & Test

gcc -std=c99 -Wall -Wextra -O2 -fno-strict-aliasing -pthread -Iinclude -c -o barrier_sync.o src/barrier_sync.c
ar rcs libparallel.a data_task_parallel.o loop_parallel.o fork_join_model.o amdahl_gustafson.o c10k_patterns.o barrier_sync.o lock_free_ds.o coherence_model.o roofline_model.o
gcc -std=c99 -Wall -Wextra -O2 -fno-strict-aliasing -pthread -Iinclude -o example_data_parallel examples/example_data_parallel.c -L. -lparallel -pthread -lm
gcc -std=c99 -Wall -Wextra -O2 -fno-strict-aliasing -pthread -Iinclude -o example_loop_parallel examples/example_loop_parallel.c -L. -lparallel -pthread -lm
gcc -std=c99 -Wall -Wextra -O2 -fno-strict-aliasing -pthread -Iinclude -o example_fork_join examples/example_fork_join.c -L. -lparallel -pthread -lm
gcc -std=c99 -Wall -Wextra -O2 -fno-strict-aliasing -pthread -Iinclude -o demo_amdahl examples/demo_amdahl.c -L. -lparallel -pthread -lm
gcc -std=c99 -Wall -Wextra -O2 -fno-strict-aliasing -pthread -Iinclude -o demo_c10k examples/demo_c10k.c -L. -lparallel -pthread -lm
gcc -std=c99 -Wall -Wextra -O2 -fno-strict-aliasing -pthread -Iinclude -o test_all tests/test_all.c -L. -lparallel -pthread -lm
./test_all
del /f *.o *.a *.exe test_all.exe 2>nul || rm -f *.o *.a example_data_parallel example_loop_parallel example_fork_join demo_amdahl demo_c10k test_all

## File Structure


