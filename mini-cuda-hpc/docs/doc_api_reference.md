# mini-cuda-hpc API Reference

## cuda_kernel_exec.h — 内核执行模型

### Launch Configuration

```c
cudaError_t compute_launch_config_1d(
    const void *kernel_func,
    int        *block_size_out,
    int        *grid_size_out,
    int         num_elements);
```
Computes optimal 1D grid/block dimensions using occupancy API.
`block_size_out` will be set to the block size that maximizes occupancy.
`grid_size_out = ceil(num_elements / block_size_out)`.

```c
cudaError_t compute_launch_config_2d(
    const void *kernel_func,
    int         dim_x, int dim_y,
    int        *bx, int *by,
    int        *gx, int *gy);
```
Computes 2D launch parameters. Block dimensions are chosen as powers of 2
to match shared memory tiling patterns.

### Occupancy

```c
cudaError_t occupancy_info(
    const void *kernel_func,
    int         block_size,
    int         dynamic_smem_bytes,
    int         registers_per_thread);
```
Prints a full occupancy report including SM count, warps per block,
active warps per SM, and theoretical occupancy percentage.

### Device Intrinsics

```c
__device__ unsigned lane_id(void);         // PTX %laneid
__device__ unsigned warp_idx(void);        // warp index in block
__device__ unsigned active_mask(void);     // active thread mask
```

### Concurrent Kernels

```c
cudaError_t launch_concurrent_kernels(
    const void *kernel_func,
    int         num_streams,
    int         total_elements,
    void       *kernel_args[]);

int max_concurrent_kernels(int device);
```

---

## cuda_mem_model.h — GPU 内存模型

### Device Memory

```c
cudaError_t device_malloc_aligned(void **devptr, size_t bytes, size_t alignment);
cudaError_t device_memory_info(size_t *total, size_t *free);
```

### Shared Memory

```c
cudaError_t shared_memory_config(int device, size_t *per_block_max, size_t *per_sm_max);
cudaError_t shared_memory_cache_preference(cudaFuncCache config);
```

### Unified Memory

```c
cudaError_t unified_malloc_preferred(void **ptr, size_t bytes, int hint_device);
cudaError_t unified_prefetch(void *ptr, size_t bytes, int device);
```

Sets preferred location hint and prefetches managed memory to a device.
Call `unified_prefetch` before a kernel launch to avoid page-fault overhead.

### Pinned & Zero-Copy

```c
cudaError_t pinned_malloc(void **ptr, size_t bytes, unsigned int flags);
cudaError_t zerocopy_alloc(void **host_ptr, void **device_ptr, size_t bytes);
```

`flags`: `cudaHostAllocDefault | cudaHostAllocPortable | cudaHostAllocMapped | cudaHostAllocWriteCombined`

### Async Copy

```c
cudaError_t async_copy(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream);
float memcpy_bandwidth_estimate(size_t bytes, cudaMemcpyKind kind);
```

---

## cuda_stream_event.h — 流与事件

### Stream Management

```c
cudaError_t stream_create(cudaStream_t *stream, unsigned int flags);
cudaError_t stream_sync(cudaStream_t stream);
cudaError_t stream_query(cudaStream_t stream);
cudaError_t stream_wait_event(cudaStream_t dst_stream, cudaEvent_t event, unsigned int flags);
```

### Event Management

```c
cudaError_t event_create_timing(cudaEvent_t *event);
cudaError_t event_record(cudaEvent_t event, cudaStream_t stream);
cudaError_t event_elapsed_ms(float *ms, cudaEvent_t start, cudaEvent_t end);
cudaError_t event_bandwidth_gbps(size_t bytes, cudaEvent_t start, cudaEvent_t end, float *gbps);
```

### Overlap Pipeline

```c
OverlapPipeline* overlap_pipeline_create(int n_streams, int total_count, size_t elem_bytes);
void overlap_pipeline_destroy(OverlapPipeline *p, int n_streams);
cudaError_t overlap_vec_add(OverlapPipeline *pipes, int n_streams, int chunk_size, int total_count);
```

Creates a multi-stream pipeline with separate device buffers per stream.
User fills host buffers and calls kernel to achieve async copy+compute overlap.

---

## cuda_coop_group.h — 协作组

### Block/Warp Sync

```c
__device__ void threadblock_sync(void);        // __syncthreads
__device__ void warp_sync(void);              // __syncwarp
__device__ unsigned warp_lane_id(void);
__device__ unsigned warp_idx_in_block(unsigned block_dim_x);
```

### Warp Primitives

```c
__device__ float warp_reduce_sum(float val);
__device__ float warp_scan_inclusive(float val);
__device__ float warp_broadcast(float val, int src_lane);
__device__ int   warp_any(int predicate);
__device__ int   warp_all(int predicate);
__device__ unsigned warp_ballot(int predicate);
```

`warp_reduce_sum` returns the sum across the warp (valid in lane 0 only).
Use `warp_broadcast(result, 0)` to distribute to all lanes.

### Cooperative Launch

```c
cudaError_t check_cooperative_launch(const void *kernel, int block_size, int dynamic_smem_bytes);
cudaError_t cooperative_kernel_launch(const void *kernel, int grid_blocks, int block_threads, int smem_bytes, cudaStream_t stream, void *kernel_args[]);
```

### WMMA

```c
cudaError_t wmma_matmul(const void *a, const void *b, void *c, int m, int n, int k);
int wmma_is_supported(void);
```

`wmma_is_supported` returns 1 if SM >= 7.0 (Volta+ Tensor Cores).
`wmma_matmul` requires the actual kernel to be compiled with `nvcc` using
`nvcuda::wmma` C++ namespace.

### MPS/MIG

```c
int mig_is_supported(int device);
int mps_is_configured(int device);
```

---

## nvlink_mpi.h — 多 GPU 互联

### Topology

```c
int gpu_count(void);
int gpu_link_type(int dev_a, int dev_b);
cudaError_t gpu_topology_dump(void);
cudaError_t gpu_p2p_bandwidth(int dev_a, int dev_b, size_t bytes, int iterations, float *gbps);
```
`gpu_link_type` returns: 0=PCIe bridge (no P2P), 1=P2P over PCIe, 2=NVLink direct.

### Peer Access

```c
cudaError_t p2p_enable(int dev_a, int dev_b);
cudaError_t p2p_disable(int dev_a, int dev_b);
int p2p_is_possible(int dev_a, int dev_b);
```

### CUDA IPC

```c
cudaError_t ipc_export(void *dev_ptr, GpuIpcExport *exp);
cudaError_t ipc_import(void **dev_ptr, const GpuIpcExport *exp);
cudaError_t ipc_close(void *dev_ptr);
```

### MPI Helpers

```c
cudaError_t mpi_device_buffer_alloc(void **d_buf, size_t bytes);
cudaError_t mpi_device_sync(void);
cudaError_t mpi_intra_node_p2p_reduce(float *d_result, float *d_partial, int count, int num_gpus);
```

### MPS/MIG

```c
cudaError_t mps_mig_status(void);
int mig_instance_count(int device);
```

---

## Examples

| File | Content |
|------|---------|
| `example_vec_add.c` | Vector addition (basic kernel launch, indexing, occupancy) |
| `example_mat_mul.c` | Tiled matrix multiplication (shared memory, coalescing) |
| `example_stream_overlap.c` | Multi-stream overlap (async copy, pipelining, timing) |

## Demos

| File | Content |
|------|---------|
| `demo_nbody.c` | N-body simulation (tiled shared memory, O(N^2) optimization) |
| `demo_reduction.c` | Parallel reduction (sequential addressing, warp shuffle, multi-pass) |
