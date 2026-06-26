# mini-cuda-hpc Optimization Guide

## 1. Memory Access Patterns

### 1.1 Coalesced Global Memory Access

Threads in a warp should access consecutive addresses. For a 128-byte L2 cache
line, 32 threads × 4 bytes = 128 bytes exactly fills one transaction.

```c
// Good: coalesced — thread i reads element i
float val = data[blockIdx.x * blockDim.x + threadIdx.x];

// Bad: strided — thread i reads element i * stride
float val = data[(blockIdx.x * blockDim.x + threadIdx.x) * N];
```

### 1.2 Shared Memory Bank Conflicts

32 banks, 4 bytes each. If two threads access the same bank at different
addresses, the accesses serialize.

```c
// Bad: column access → bank conflict (thread i = bank i%32)
smem[threadIdx.y][threadIdx.x] = ...;  // consecutive x → different banks ✓

// Good: padding to avoid conflicts
__shared__ float smem[TILE][TILE + 1];  // +1 avoids conflict on column access
```

### 1.3 Texture / Read-Only Cache

For read-only global memory with 2D spatial locality, use `__ldg()` or
mark pointers with `const __restrict__`:

```c
const float * __restrict__ input;  // enables read-only cache (L1/texture)
float val = __ldg(&input[idx]);    // explicit load via read-only cache
```

## 2. Occupancy Tuning

### 2.1 Register Pressure

Use `--ptxas-options=-v` to see register usage.
If a kernel uses too many registers, occupancy drops.

```bash
nvcc -Xptxas -v kernel.cu
# ptxas info: Used 64 registers, 8192 bytes smem
```

Reduce registers:
- Move variables to shared memory
- Use `__launch_bounds__(maxThreadsPerBlock, minBlocksPerSM)`
- Split large kernels into smaller ones

### 2.2 Shared Memory Balancing

On SM 8.0 (A100): 164 KB shared memory per SM.
Max occupancy at 256 threads/block:
- 164 KB / 4 blocks = 41 KB per block
- 256 threads × 32 regs × 4 bytes = 32 KB register file per block

### 2.3 Auto-Tuning Script Pattern

```c
for (block_size = 32; block_size <= 1024; block_size *= 2) {
    int min_grid, blocks_per_sm;
    cudaOccupancyMaxPotentialBlockSize(&min_grid, &blocks_per_sm,
                                        kernel, 0, block_size);
    float occ = (float)(blocks_per_sm * block_size) /
                max_threads_per_sm * 100.0f;
    printf("Block=%d, Occupancy=%.1f%%\n", block_size, occ);
}
```

## 3. Stream Concurrency

### 3.1 Effective Overlap

To overlap compute and copy:
1. Use pinned host memory (`cudaHostAlloc`)
2. Use non-blocking streams (`cudaStreamNonBlocking`)
3. Use `cudaMemcpyAsync` with streams
4. Have multiple async copy engines (H2D and D2H can proceed simultaneously
   with kernel execution on some GPUs)

### 3.2 Pipeline Depth

```
Stream 0: H2D[0] → Kernel[0] → D2H[0]
Stream 1:          H2D[1] → Kernel[1] → D2H[1]
Stream 2:                    H2D[2] → Kernel[2] → D2H[2]
```

With 3 stages, theoretical maximum speedup is 3× for large enough chunks.

### 3.3 Event-Based Dependencies

```c
cudaEventRecord(h2d_done[i], stream[i]);
cudaStreamWaitEvent(kernel_stream, h2d_done[i], 0);
```
Use events to enforce ordering between streams without host synchronization.

## 4. Warp-Level Optimization

### 4.1 Divergence Minimization

```c
// Bad: warp divergence on boundary
if (threadIdx.x % 2 == 0) { /* path A */ } else { /* path B */ }

// Good: consecutive threads take same path
if (threadIdx.x < 16) { /* path A */ } else { /* path B */ }
```

### 4.2 Shuffle vs Shared Memory

For warp-level reductions, prefer shuffle over shared memory:
- No shared memory allocation (higher occupancy)
- No `__syncthreads()` needed within warp
- Lower latency

```c
// Warp-level sum (faster than shared memory)
float val;
val += __shfl_down_sync(0xFFFFFFFF, val, 16);
val += __shfl_down_sync(0xFFFFFFFF, val, 8);
val += __shfl_down_sync(0xFFFFFFFF, val, 4);
val += __shfl_down_sync(0xFFFFFFFF, val, 2);
val += __shfl_down_sync(0xFFFFFFFF, val, 1);
```

### 4.3 Cooperative Groups (CC 7.0+)

Use `cooperative_groups` for more explicit group management:
- `tiled_partition<32>(thread_block)` for warp-level tiles
- `grid_group::sync()` for grid-level barriers (requires cooperative launch)

## 5. Multi-GPU Optimization

### 5.1 NVLink Topology Awareness

Query topology with `nvidia-smi topo -m` or `gpu_topology_dump()`.
Place data on GPUs connected via NVLink to minimize P2P latency.

Typical bandwidth hierarchy:
- NVLink 3.0 (A100): 600 GB/s per link
- NVLink 4.0 (H100): 900 GB/s per link
- PCIe 4.0 x16: ~32 GB/s
- PCIe 3.0 x16: ~16 GB/s

### 5.2 GPU-Aware MPI

When using MPI with CUDA, pass device pointers directly:
```c
MPI_Send(d_buffer, count, MPI_FLOAT, dest, tag, MPI_COMM_WORLD);
```
No need to copy to host first — MPI library handles PCIe/NVLink/NIC DMA.

### 5.3 Intra-Node P2P Reduce

For reductions across 2–8 GPUs on one node:
```c
mpi_intra_node_p2p_reduce(d_result, d_partial, count, num_gpus);
```
Uses `cudaMemcpyPeer` with P2P access instead of host round-trip.

## 6. Profiling & Debugging

### 6.1 nvprof / nsys

```bash
nvprof --print-gpu-trace ./program
nsys profile --stats=true ./program

# Key metrics to watch:
# - gld_efficiency (global load): >80% is good
# - gst_efficiency (global store)
# - shared_efficiency
# - stall_* reasons
# - achieved_occupancy vs theoretical_occupancy
```

### 6.2 cuda-memcheck

```bash
cuda-memcheck ./program     # out-of-bounds, misaligned access
compute-sanitizer ./program  # newer tool (CUDA 10.2+)
```

### 6.3 Common Pitfalls

| Symptom | Likely Cause |
|---------|-------------|
| Low global load efficiency | Uncoalesced access, misalignment |
| Low occupancy | Too many registers, large shared memory |
| High warp divergence | Uneven if-else within warps |
| Kernel launch timeout | TDR (Windows) / watchdog timer (Linux) |
| `cudaErrorUnknown` | GPU reset, out of memory |
| cudaErrorIllegalAddress | Out-of-bounds memory access in kernel |

## 7. Performance Tuning Checklist

1. [ ] Coalesced global memory access (adjacent threads → adjacent addresses)
2. [ ] Shared memory bank-conflict-free layout (pad if needed)
3. [ ] Occupancy > 50% (check registers and shared memory usage)
4. [ ] Minimize warp divergence (boundary conditions at block level)
5. [ ] Use warp shuffle for small reductions
6. [ ] Overlap compute with data transfers (multiple streams + pinned memory)
7. [ ] Prefetch unified memory before kernel launch
8. [ ] Use `const __restrict__` for read-only inputs
9. [ ] Consider `float4` / `double2` vectorized loads for bandwidth
10. [ ] Profile with nvprof/nsys, iterate based on stall reasons

## 8. Architecture-Specific Notes

### Pascal (SM 6.0)
- Unified memory with page faulting (first CUDA 8)
- 64 KB shared memory default
- NVLink 1.0 (P100)

### Volta (SM 7.0)
- Independent thread scheduling (explicit __syncwarp needed)
- Tensor Cores (fp16)
- 96 KB shared memory configurable
- NVLink 2.0 (V100)

### Turing (SM 7.5)
- Integer Tensor Cores (INT8/INT4)
- Unified L1/texture cache

### Ampere (SM 8.0)
- 164 KB shared memory (configurable L1/smem split)
- TF32 Tensor Core format
- MIG support (A100)
- NVLink 3.0, PCIe 4.0

### Hopper (SM 9.0)
- FP8 Tensor Cores
- TMA (Tensor Memory Accelerator)
- Thread block clusters
- NVLink 4.0, PCIe 5.0
