#ifndef CUDA_MEM_MODEL_H
#define CUDA_MEM_MODEL_H

#ifdef __cplusplus
extern "C" {
#endif

#include <cuda_runtime.h>
#include <stddef.h>

/* ========================================================================
 * CUDA Memory Model — GPU 内存模型
 * ========================================================================
 *
 * Memory hierarchy (fastest → slowest):
 *   Register     — per-thread, fastest, limited (255 max)
 *   Shared       — per-block, __shared__, on-chip SRAM (~48–164 KB/SM)
 *   Constant     — read-only, cached, __constant__, 64 KB
 *   Texture      — read-only, cached, spatially optimized, bound to global
 *   Local        — register spill → off-chip (L1/L2 cached)
 *   Global       — device DRAM (HBM2/3), largest, highest latency
 *
 * Host memory:
 *   Pinned (page-locked) — cudaMallocHost / cudaHostAlloc, higher BW DMA
 *   Pageable             — default malloc, must stage through pinned
 *   Unified (managed)    — cudaMallocManaged, single pointer, page migration
 *   Zero-copy            — cudaHostAlloc + cudaHostGetDevicePointer
 */

/* ------------------------------------------------------------------------
 * Global Memory — 全局内存 (Device DRAM)
 * ------------------------------------------------------------------------
 * cudaMalloc(void **devPtr, size_t size)
 * cudaFree(void *devPtr)
 *
 * Best practice: coalesced access — adjacent threads access adjacent
 * addresses (128-byte aligned for L2 cache line).
 */

/**
 * Allocate device memory with alignment guarantee.
 * @param devptr  [out] device pointer
 * @param bytes   size in bytes
 * @param alignment alignment (must be power of 2)
 */
cudaError_t device_malloc_aligned(void **devptr, size_t bytes, size_t alignment);

/**
 * Query total global memory and free global memory on device.
 */
cudaError_t device_memory_info(size_t *total, size_t *free);

/* ------------------------------------------------------------------------
 * Shared Memory — 共享内存
 * ------------------------------------------------------------------------
 * __shared__ type name[size];                    — static allocation
 * extern __shared__ type name[];                 — dynamic (third <<<>>> arg)
 *
 * Bank conflict: 32 banks × 4 bytes. Multiple threads accessing
 * the same bank → conflict (serialize). Padding can avoid conflicts.
 */

/**
 * Query shared memory per block for a given configuration.
 */
cudaError_t shared_memory_config(int device, size_t *per_block_max, size_t *per_sm_max);

/**
 * Set preferred L1/shared memory split on devices that support it.
 * @param config: cudaFuncCachePreferNone/Shared/L1/Equal
 */
cudaError_t shared_memory_cache_preference(cudaFuncCache config);

/* ------------------------------------------------------------------------
 * Constant Memory — 常量内存
 * ------------------------------------------------------------------------
 * __constant__ type name[size];
 * cudaMemcpyToSymbol(symbol, src, count, offset, kind)
 *
 * 64 KB max. Broadcast to all threads in a warp when same address is read.
 * Best for: lookup tables, filter coefficients, read-only parameters.
 */

/* ------------------------------------------------------------------------
 * Unified Memory — 统一内存 (cudaMallocManaged)
 * ------------------------------------------------------------------------
 * Single pointer accessible from both host & device.
 * Page migration: pages faulted in on first access (Volta+ HW support).
 * cudaMemAdvise: hint the driver about usage pattern.
 */

/**
 * Allocate managed memory with preferred location hint.
 * @param hint_device  if non-negative, set preferred location to that device
 */
cudaError_t unified_malloc_preferred(void **ptr, size_t bytes, int hint_device);

/**
 * Prefetch managed memory to a specific device.
 */
cudaError_t unified_prefetch(void *ptr, size_t bytes, int device);

/* ------------------------------------------------------------------------
 * Pinned (Page-Locked) Host Memory — 锁定页主机内存
 * ------------------------------------------------------------------------
 * cudaMallocHost / cudaHostAlloc / cudaHostRegister
 * Higher PCIe bandwidth (~6–12 GB/s vs ~2–4 GB/s for pageable).
 * Too much pinned memory can degrade system performance.
 */

/**
 * Allocate page-locked host memory with optional flags.
 * flags: cudaHostAllocDefault / Portable / Mapped (zero-copy) / WriteCombined
 */
cudaError_t pinned_malloc(void **ptr, size_t bytes, unsigned int flags);

/* ------------------------------------------------------------------------
 * Zero-Copy — 零拷贝
 * ------------------------------------------------------------------------
 * Host memory mapped into device address space.
 * cudaHostAlloc(..., cudaHostAllocMapped) → cudaHostGetDevicePointer
 * Kernel reads/writes to host memory directly over PCIe.
 * Useful when GPU runs out of device memory or for sparse access patterns.
 */

/**
 * Set up zero-copy: host memory accessible from device kernel.
 * Returns both host and device pointers.
 */
cudaError_t zerocopy_alloc(void **host_ptr, void **device_ptr, size_t bytes);

/* ------------------------------------------------------------------------
 * cudaMemcpy wrappers — 数据传输封装
 * ------------------------------------------------------------------------
 * cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice
 * cudaMemcpyAsync (with stream for overlap)
 * cudaMemcpyDefault (unified memory auto-detect direction)
 */

/**
 * Async copy with implicit synchronization using a stream.
 */
cudaError_t async_copy(
    void       *dst,
    const void *src,
    size_t      bytes,
    cudaMemcpyKind kind,
    cudaStream_t   stream);

/**
 * Get achievable bandwidth estimate (MB/s) for given transfer size.
 */
float memcpy_bandwidth_estimate(size_t bytes, cudaMemcpyKind kind);

/* ------------------------------------------------------------------------
 * cudaMemcpy2D / cudaMemcpy3D — 多维拷贝 (L3: Engineering)
 * ------------------------------------------------------------------------
 * For 2D/3D arrays with pitch (row padding for alignment).
 * cudaMemcpy2D: copies a rectangular region between linear/pitched memory.
 * cudaMemcpy3D: copies a 3D volume.
 *
 * Pitch = row length + padding to meet alignment (typically 256 or 512 bytes).
 * cudaMallocPitch(&ptr, &pitch, width_bytes, height) allocates pitched memory.
 */

/**
 * Perform a pitched 2D copy (host ↔ device or device ↔ device).
 * @param dst       destination pointer
 * @param dpitch    destination pitch (bytes per row)
 * @param src       source pointer
 * @param spitch    source pitch (bytes per row)
 * @param width     bytes per row to copy (≤ dpitch, ≤ spitch)
 * @param height    number of rows
 * @param kind      direction of copy
 */
cudaError_t memcpy2d_pitched(
    void          *dst,
    size_t         dpitch,
    const void    *src,
    size_t         spitch,
    size_t         width,
    size_t         height,
    cudaMemcpyKind kind);

/**
 * Allocate pitched device memory for 2D data.
 * @param ptr     [out] device pointer
 * @param pitch   [out] actual pitch (bytes per row, includes padding)
 * @param width   requested width in bytes
 * @param height  number of rows
 */
cudaError_t malloc2d_pitched(
    void   **ptr,
    size_t  *pitch,
    size_t   width,
    size_t   height);

/**
 * 3D copy parameters (wraps cudaMemcpy3DParms).
 */
typedef struct {
    void          *dst_ptr;
    size_t         dpitch;    /* bytes per row */
    size_t         dspitch;   /* bytes per 2D slice (dpitch * height) */
    const void    *src_ptr;
    size_t         spitch;
    size_t         sspitch;
    size_t         width;     /* bytes per row to copy */
    size_t         height;    /* rows per slice */
    size_t         depth;     /* number of slices */
    cudaMemcpyKind kind;
} Copy3DParams;

/**
 * Perform a 3D memory copy.
 */
cudaError_t memcpy3d_volume(const Copy3DParams *params);

/* ------------------------------------------------------------------------
 * Texture Memory — 纹理内存 (L8: Advanced Topic)
 * ------------------------------------------------------------------------
 * Texture memory provides:
 *   - Spatial locality optimization (2D/3D cache tiling)
 *   - Hardware interpolation (bilinear, trilinear)
 *   - Automatic border handling (clamp, wrap, mirror)
 *   - Normalized coordinates ([0,1] or integer addressing)
 *
 * cudaTextureObject_t: unified texture API (CUDA 5.0+).
 * cudaResourceDesc: describes the memory region.
 * cudaTextureDesc: describes addressing, filtering, border modes.
 */

/**
 * Create a 1D texture object for linear interpolation on device memory.
 * @param tex       [out] texture object
 * @param dev_ptr   device pointer to bind
 * @param count     number of float elements
 * @return cudaSuccess on success
 */
cudaError_t texture1d_create_linear(
    cudaTextureObject_t *tex,
    float                *dev_ptr,
    int                   count);

/**
 * Create a 2D texture object with normalized coordinates [0,1].
 * @param tex       [out] texture object
 * @param dev_ptr   device pointer (pitched 2D)
 * @param width     number of float elements per row
 * @param height    number of rows
 * @param pitch     bytes per row (from cudaMallocPitch)
 */
cudaError_t texture2d_create_normalized(
    cudaTextureObject_t *tex,
    float                *dev_ptr,
    int                   width,
    int                   height,
    size_t                pitch);

/**
 * Sample a 1D texture at normalized coordinate (device code helper).
 * @param tex    texture object
 * @param x      coordinate in [0, 1]
 * @return       interpolated value
 */
__device__ __forceinline__ float tex1d_fetch(
    cudaTextureObject_t tex, float x);

/**
 * Sample a 2D texture at normalized coordinates.
 */
__device__ __forceinline__ float tex2d_fetch(
    cudaTextureObject_t tex, float x, float y);

/**
 * Destroy a texture object.
 */
cudaError_t texture_destroy(cudaTextureObject_t tex);

/* ------------------------------------------------------------------------
 * Memory Pool / Sub-Allocator — 内存池 (L3: Engineering Structure)
 * ------------------------------------------------------------------------
 * Manage a large GPU allocation with sub-allocation to reduce allocation
 * overhead and memory fragmentation. Useful for persistent workloads
 * (e.g. inference engines, streaming tasks).
 */

typedef struct {
    void   *base;         /* base of the pool (single large cudaMalloc) */
    size_t  total_bytes;  /* total pool size */
    size_t  used_bytes;   /* currently allocated bytes */
    size_t  peak_bytes;   /* peak concurrent allocation */
    int     num_allocations; /* number of active sub-allocations */
} GPUMemPool;

/**
 * Create a memory pool with a fixed size on the current device.
 * @param pool       [out] pool handle
 * @param pool_bytes total pool size. If 0, allocate 75% of free device memory.
 */
cudaError_t mempool_create(GPUMemPool *pool, size_t pool_bytes);

/**
 * Sub-allocate from the pool (bump allocator: no free).
 * For a general-purpose pool, implement a free-list internally.
 * @param pool  pool handle
 * @param bytes requested size
 * @param ptr   [out] offset pointer into pool
 * @return cudaSuccess, or cudaErrorMemoryAllocation if pool exhausted
 */
cudaError_t mempool_alloc(GPUMemPool *pool, size_t bytes, void **ptr);

/**
 * Reset the pool (bump pointer back to zero).
 * All previously returned pointers become invalid.
 */
cudaError_t mempool_reset(GPUMemPool *pool);

/**
 * Destroy the pool and free the underlying allocation.
 */
cudaError_t mempool_destroy(GPUMemPool *pool);

/**
 * Print pool statistics.
 */
void mempool_stats(const GPUMemPool *pool);

/* ------------------------------------------------------------------------
 * Memory Advice — 内存建议 (L5: Algorithmic optimization)
 * ------------------------------------------------------------------------
 * cudaMemAdvise: give the driver hints about memory usage patterns.
 *   cudaMemAdviseSetReadMostly:     data is mostly read, duplicate across devices
 *   cudaMemAdviseSetPreferredLocation:  prefer a specific device
 *   cudaMemAdviseSetAccessedBy:     which devices will access this memory
 */

/**
 * Set memory advice for managed memory.
 * @param ptr     managed memory pointer
 * @param bytes   size
 * @param advice  one of the cudaMemAdvise constants
 * @param device  device ID for device-specific advice
 */
cudaError_t memadvice_set(
    void   *ptr,
    size_t  bytes,
    int     advice,
    int     device);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_MEM_MODEL_H */
