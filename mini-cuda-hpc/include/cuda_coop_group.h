#ifndef CUDA_COOP_GROUP_H
#define CUDA_COOP_GROUP_H

#ifdef __cplusplus
extern "C" {
#endif

#include <cuda_runtime.h>

/* ========================================================================
 * Cooperative Groups — 协作组
 * ========================================================================
 *
 * Introduced in CUDA 9. Provides explicit, flexible thread grouping.
 *
 * Group types (smallest → largest):
 *   coalesced_group     — threads in a warp executing same path (CUDA 9+)
 *   thread_block_tile   — partition of a block (warp-level or <32 threads)
 *   thread_block        — all threads in current block (CUDA 9+)
 *   grid_group           — all threads in the grid (CUDA 9+, requires
 *                           cooperative launch cudaLaunchCooperativeKernel)
 *   multi_grid_group     — across all GPUs (CUDA 10.2+)
 *
 * Synchronization:
 *   __syncthreads()              — barrier within a thread block
 *   cooperative_groups::sync()   — barrier within any group
 *   grid.sync()                  — grid-level barrier (cooperative launch)
 *
 * Important: __syncthreads() is per-block only; use cooperative_groups
 * for block-level or warp-level sync.
 */

/* ------------------------------------------------------------------------
 * Thread Block Cooperative Utilities
 * ------------------------------------------------------------------------
 * These functions can be called from __device__ code.
 * They emulate cooperative_groups concepts in C interface.
 */

/**
 * Block-level barrier (wraps __syncthreads).
 */
__device__ __forceinline__ void threadblock_sync(void);

/**
 * Return lane ID within the warp (0..31).
 */
__device__ __forceinline__ unsigned warp_lane_id(void);

/**
 * Return warp index within the block.
 */
__device__ __forceinline__ unsigned warp_idx_in_block(unsigned block_dim_x);

/**
 * Warp-level barrier (no-op on current hardware — warps execute in lockstep).
 * Useful for future-proofing code.
 */
__device__ __forceinline__ void warp_sync(void);

/* ------------------------------------------------------------------------
 * Warp-Level Primitives — 线程束级原语
 * ------------------------------------------------------------------------
 * __shfl_sync, __shfl_up_sync, __shfl_down_sync, __shfl_xor_sync
 * __any_sync, __all_sync, __ballot_sync
 * __match_any_sync, __match_all_sync (Volta+)
 */

/**
 * Warp-level reduction using shuffle (__shfl_down_sync).
 * @param val  value from each lane
 * @return     sum of all val across the warp (only lane 0 is valid)
 */
__device__ __forceinline__ float warp_reduce_sum(float val);

/**
 * Warp-level inclusive prefix sum (scan) using shuffle.
 */
__device__ __forceinline__ float warp_scan_inclusive(float val);

/**
 * Broadcast a value from lane 0 to all lanes in the warp.
 */
__device__ __forceinline__ float warp_broadcast(float val, int src_lane);

/**
 * Warp vote: check if any thread has predicate true.
 */
__device__ __forceinline__ int warp_any(int predicate);

/**
 * Warp vote: check if all threads have predicate true.
 */
__device__ __forceinline__ int warp_all(int predicate);

/**
 * Warp ballot: return bitmask of threads with predicate true.
 */
__device__ __forceinline__ unsigned warp_ballot(int predicate);

/* ------------------------------------------------------------------------
 * Tile-Level (sub-warp) Operations
 * ------------------------------------------------------------------------
 * tiled_partition: split a thread block into tiles of size tile_sz
 * (tile_sz must be power of 2, ≤ warpSize).
 * Useful for cooperative loading into shared memory with granular sync.
 */

/* ------------------------------------------------------------------------
 * Cooperative Launch — 协作启动
 * ------------------------------------------------------------------------
 * cudaLaunchCooperativeKernel: guarantees all blocks of the grid
 * can run concurrently on the device (needed for grid.sync()).
 *
 * Constraints:
 *   - Total blocks ≤ device limit (cudaDevAttrCooperativeLaunch)
 *   - Shared memory × blocks ≤ total SM shared memory
 *   - Registers × threads ≤ total SM registers
 */

/**
 * Check if a kernel can be launched cooperatively with given parameters.
 * @param kernel              kernel function pointer
 * @param block_size          threads per block
 * @param dynamic_smem_bytes  dynamic shared memory per block
 * @return cudaSuccess if cooperative launch is feasible
 */
cudaError_t check_cooperative_launch(
    const void *kernel,
    int         block_size,
    int         dynamic_smem_bytes);

/**
 * Launch a kernel in cooperative mode (supports grid.sync()).
 */
cudaError_t cooperative_kernel_launch(
    const void *kernel,
    int         grid_blocks,
    int         block_threads,
    int         smem_bytes,
    cudaStream_t stream,
    void       *kernel_args[]);

/* ------------------------------------------------------------------------
 * Warp Matrix Multiply-Accumulate (WMMA) — 线程束矩阵乘加
 * ------------------------------------------------------------------------
 * Available on Volta+ (SM 7.0+). Uses Tensor Cores.
 * Tile sizes: 16×16×16 for fp16, 8×8×4 for double.
 *
 * Note: WMMA requires nvcuda::wmma namespace in C++. For C99, we provide
 * a host-side wrapper that invokes a __global__ kernel using WMMA intrinsics
 * internally (the wrapper kernel is compiled as .cu with nvcc).
 */

/**
 * Perform a matrix multiply C = A × B + C using WMMA Tensor Cores.
 * All matrices are stored row-major.
 * @param m, n, k    dimensions: A(m×k), B(k×n), C(m×n)
 * @param a, b, c    device pointers (float half-precision stored as half or float)
 */
cudaError_t wmma_matmul(
    const void *a,
    const void *b,
    void       *c,
    int         m,
    int         n,
    int         k);

/**
 * Query if the current device supports WMMA (Tensor Cores).
 * @return 1 if supported, 0 otherwise
 */
int wmma_is_supported(void);

/* ------------------------------------------------------------------------
 * Multi-Instance GPU (MIG) / Multi-Process Service (MPS) Detection
 * ------------------------------------------------------------------------
 */
int mig_is_supported(int device);
int mps_is_configured(int device);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_COOP_GROUP_H */
