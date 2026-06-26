# Course Alignment — mini-cuda-hpc

## Berkeley — CS 267: Applications of Parallel Computers

| Topic | mini-cuda-hpc Coverage |
|-------|----------------------|
| GPU Architecture | compute_launch_config, occupancy_info, roofline_model |
| Roofline Model | roofline_model_build(), roofline_analyze(), roofline_achievable_gflops() |
| Parallel Reduction | reduce_naive, reduce_sequential, reduce_warp_shuffle (3 methods) |
| N-Body Methods | nbody_kernel_tiled (shared memory tiling, O(N^2)) |
| Collective Communication | ring_allreduce_sum, gpu_broadcast, gpu_gather |
| MPI + GPU | mpi_device_buffer_alloc, mpi_intra_node_p2p_reduce |
| Performance Tuning | occupancy_info, kernel_launch_overhead, overlap pipeline |

## CMU — 15-418/618: Parallel Computer Architecture and Programming

| Topic | mini-cuda-hpc Coverage |
|-------|----------------------|
| SIMT Execution | lane_id(), warp_idx(), active_mask(), warp-level divergence |
| Memory Hierarchy | Global/Shared/Constant/Texture/Unified memory APIs |
| Shared Memory Optimization | Tiled matmul with bank-conflict avoidance |
| Synchronization | threadblock_sync, warp_sync, cooperative launch |
| Fine-grained Parallelism | Warp shuffle primitives, block reduce |
| Heterogeneous Computing | Amdahl GPU speedup, transfer overhead analysis |

## Stanford — CS 149: Parallel Computing

| Topic | mini-cuda-hpc Coverage |
|-------|----------------------|
| CUDA Programming Model | Thread hierarchy, kernel launch, indexing |
| Memory Model | Coalesced access, pinned memory, unified memory |
| Streams & Events | Async execution, overlap, event-based timing |
| Performance Optimization | Occupancy tuning, roofline analysis, bandwidth estimation |
| Advanced CUDA | Dynamic parallelism, cooperative groups, WMMA |

## MIT — 6.004: Computation Structures

| Topic | mini-cuda-hpc Coverage |
|-------|----------------------|
| Memory Hierarchy | Register -> Shared -> Global abstraction |
| Parallelism Models | SIMT model, warp-level lockstep |
| Performance Bounds | Roofline, Amdahl, Arithmetic Intensity |
| Instruction-level parallelism | Warp scheduling, occupancy |

## UT Austin — ECE 382V: VLSI Design / Parallel Systems

| Topic | mini-cuda-hpc Coverage |
|-------|----------------------|
| Multi-GPU Systems | NVLink topology, P2P, GPUDirect |
| Interconnect | gpu_link_type, gpu_topology_dump, p2p_bandwidth |
| NUMA Architecture | gpu_numa_node, gpu_numa_cpus |
| MIG/MPS | mig_is_supported, mps_is_configured |

## ETH Zurich — 263-3501: Parallel Programming

| Topic | mini-cuda-hpc Coverage |
|-------|----------------------|
| Cooperative Groups | Programmable thread grouping, tiled_partition |
| Warp-level Programming | Shuffle, vote, ballot intrinsics |
| Synchronization Patterns | Grid-level sync, block-level barriers |

## Cambridge — Part II: Concurrent and Distributed Systems

| Topic | mini-cuda-hpc Coverage |
|-------|----------------------|
| Concurrency Models | Streams, events, async execution |
| Event-based Sync | EventChain, stream_wait_event |
| Deadlock Avoidance | Stream callback restrictions documented |

## 清华 — 高性能计算导论

| Topic | mini-cuda-hpc Coverage |
|-------|----------------------|
| CUDA基础 | Kernel launch, thread indexing, block/grid |
| 内存优化 | Coalesced access, shared memory, bank conflicts |
| 规约算法 | 3种规约算法实现与对比 |
| 多GPU编程 | P2P, NVLink, ring allreduce |

## Georgia Tech — CS 6290: High Performance Computer Architecture

| Topic | mini-cuda-hpc Coverage |
|-------|----------------------|
| GPU Microarchitecture | SM structure, warp scheduler, register file |
| Memory System | L1/L2 cache, shared memory, HBM bandwidth |
| Performance Analysis | Occupancy, roofline, bandwidth utilization |
| Tensor Cores | WMMA API, SM 7.0+ support detection |
