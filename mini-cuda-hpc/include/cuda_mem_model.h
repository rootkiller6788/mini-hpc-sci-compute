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

#ifdef __cplusplus
}
#endif

#endif /* CUDA_MEM_MODEL_H */
