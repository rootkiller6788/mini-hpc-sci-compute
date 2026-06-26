# Course Tree ¡ª mini-cuda-hpc Prerequisites

## Dependency Graph

mini-cuda-hpc depends on:
- C Programming (C99)
- Computer Architecture Basics (memory hierarchy, pipelining)
- Parallel Computing Concepts (Amdahl Law, data parallelism)
- Operating Systems (virtual memory, DMA)
- Computer Networks (for multi-GPU/MPI)
- Linear Algebra (for matmul, N-body)

## Module Internal Dependencies

cuda_kernel_exec (L1-L4 fundamentals)
 -> cuda_mem_model (memory management)
 -> cuda_stream_event (async execution)
 -> cuda_coop_group (advanced synchronization)
 -> nvlink_mpi (multi-GPU, depends on P2P)

All modules -> examples/ & demos/

## Knowledge Progression

Phase 1: Basics (L1-L2)
  - Thread hierarchy, kernel launch, warp execution, occupancy
  - First kernel: example_vec_add.c

Phase 2: Memory (L2-L3)
  - Global/shared/constant/texture/unified/pinned memory
  - Tiled matrix multiply: example_mat_mul.c
  - Coalescing, bank conflicts, unified memory prefetch

Phase 3: Async & Overlap (L3)
  - Streams, events, async memcpy
  - Stream overlap pipeline: example_stream_overlap.c
  - Pinned memory, copy engines, event chains

Phase 4: Advanced GPU (L4-L5, L8)
  - Cooperative groups, warp shuffle, atomics
  - Reduction algorithms: demo_reduction.c
  - Roofline model, Amdahl Law analysis
  - Bitonic sort, WMMA (Tensor Cores)

Phase 5: Multi-GPU (L5, L8)
  - NVLink, P2P, GPUDirect
  - Ring allreduce, broadcast, gather
  - NUMA affinity, MIG/MPS

## External Dependencies

CUDA Toolkit >= 11.0 (nvcc, cuda_runtime.h)
NVIDIA Driver >= 450
Compute Capability >= 6.0 (Pascal)
MPI Library (optional): OpenMPI/MPICH for USE_MPI
