# Knowledge Graph ！ mini-cuda-hpc

## L1: Definitions (15 items) ！ COMPLETE
1. Thread Hierarchy: Grid > Block > Warp > Thread
2. Memory Hierarchy: Register > Shared > L1/L2 > Global (HBM) > Host (PCIe)
3. dim3: 3D launch configuration (gridDim, blockDim)
4. cudaStream_t: asynchronous operation queue
5. cudaEvent_t: synchronization/timing point
6. Cooperative Group: explicit thread grouping (block, warp, grid, multi-grid)
7. GPU Topology: NVLink (600-900 GB/s), PCIe (16-32 GB/s), P2P
8. MIG: Multi-Instance GPU partitioning (A100/A30/H100)
9. MPS: Multi-Process Service (context sharing)
10. OverlapPipeline: multi-stream pipeline for H2D/kernel/D2H overlap
11. GPUMemPool: GPU memory sub-allocator
12. RooflineModel: peak FLOPS, peak BW, ridge point
13. KernelTiming: event-based kernel timing with warmup
14. Copy3DParams: 3D memcpy parameter struct
15. EventChain: N-stage pipeline event dependency management

## L2: Core Concepts (10 items) ！ COMPLETE
1. SIMT Execution Model: 32-thread warp lockstep
2. Memory Coalescing: adjacent threads -> adjacent addresses
3. Occupancy: active_warps / max_warps_per_SM
4. Asynchronous Execution: default stream vs non-blocking streams
5. Cooperative Synchronization: __syncthreads, __syncwarp, grid.sync()
6. P2P Direct Access: kernel reads/writes peer GPU memory
7. Unified Memory: single pointer, page migration (Volta+)
8. Texture Memory: spatial locality, HW interpolation, border handling
9. Atomic Operations: read-modify-write atomicity across threads
10. Warp Primitives: shuffle (__shfl_sync), vote (__any/all/ballot_sync)

## L3: Engineering Structures (10 items) ！ COMPLETE
1. Launch Config: occupancy-optimal grid/block sizing
2. Memory Pool: bump allocator with reset
3. Overlap Pipeline: multi-stream with pinned memory + async copy
4. Event Chain: cross-stream dependency orchestration
5. CUDA IPC: inter-process GPU memory sharing
6. Stream Priority: high/low priority compute streams
7. Stream Callback: host function at stream milestones
8. 2D/3D Memcpy: pitched memory with alignment
9. NUMA Affinity: GPU-to-CPU socket mapping
10. Kernel Timing: event-based measurement with warmup iterations

## L4: Standards/Theorems (7 items) ！ COMPLETE
1. Amdahl''s Law: S = 1 / ((1-P) + P/S_gpu)
2. Amdahl + Transfer: T_total = T_host + T_device + T_transfer
3. Roofline Model (Williams 2009): P = min(Peak_FLOPS, BW * AI)
4. Arithmetic Intensity: AI = FLOPS / bytes_transferred
5. Occupancy Formula: O = active_warps / max_warps_per_SM * 100%
6. NVLink Topology: link type classification (PCIe/P2P/NVLink)
7. Welford''s Algorithm: single-pass mean and variance (1962)

## L5: Algorithms/Methods (14 items) ！ COMPLETE
1. Tiled Matrix Multiplication (shared memory + bank conflict avoidance)
2. Parallel Reduction: naive (interleaved), sequential addressing, warp-shuffle
3. N-Body Simulation: tiled O(N^2) with Verlet integration
4. Warp Reduction (shuffle-based): log2(N) steps, 5 shuffle ops
5. Warp Inclusive Scan (shuffle-based): 5 shuffle ops, log2(N) steps
6. Block Reduction: shared memory tree + warp final stage
7. Bitonic Sort (warp-level): O(log^2 n), butterfly swap pattern
8. Order Statistic (k-th element): sort + broadcast
9. Ring Allreduce: scatter-reduce + allgather, 2(N-1)/N * S data
10. GPU Broadcast: binary tree + P2P, fallback to host staging
11. GPU Gather: P2P copy from all GPUs to root
12. GPU All-to-All: personalized exchange via P2P
13. Histogram: atomicAdd on global bins
14. Stream Overlap Pipelining: 3-stage H2D-kernel-D2H overlap

## L6: Canonical Problems (6 items) ！ COMPLETE
1. Vector Addition: baseline CUDA kernel launch pattern
2. Matrix Multiplication: tiled shared memory with coalesced access
3. N-Body Simulation: gravitational all-pairs force computation
4. Parallel Reduction: fundamental HPC/ML primitive
5. Stream Overlap Pipeline: copy-compute overlap optimization
6. Multi-GPU Allreduce: distributed reduction across GPUs

## L7: Applications (3 items) ！ COMPLETE
1. Scientific Simulation: N-body gravitational dynamics
2. Machine Learning Primitives: parallel reduction for loss/norm/gradient
3. Stream Processing: async data pipeline for real-time workloads

## L8: Advanced Topics (9 items) ！ PARTIAL+
1. WMMA / Tensor Cores (SM 7.0+): matrix multiply-accumulate
2. Cooperative Launch (grid.sync): grid-level barriers
3. MIG (Multi-Instance GPU): GPU partitioning
4. MPS (Multi-Process Service): context sharing
5. Dynamic Parallelism (CDP): kernel-launched kernels
6. Texture Memory: hardware interpolation, normalized coords
7. GPU-Aware MPI: direct GPU buffer passing
8. CUDA IPC: inter-process memory sharing
9. Bitonic Sort Network: data-parallel GPU sorting

## L9: Industry Frontiers (6 items) ！ PARTIAL (documented)
1. Hopper SM 9.0 / Thread Block Clusters
2. Tensor Memory Accelerator (TMA)
3. FP8 Tensor Cores (H100)
4. AI Compilers: Triton, MLIR
5. Confidential Computing: GPU TEE
6. NVLink 4.0 / NVSwitch (DGX H100)
