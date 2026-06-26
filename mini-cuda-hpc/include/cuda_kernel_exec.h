#ifndef CUDA_KERNEL_EXEC_H
#define CUDA_KERNEL_EXEC_H

#ifdef __cplusplus
extern "C" {
#endif

#include <cuda_runtime.h>

/* ========================================================================
 * CUDA Kernel Execution Model — 内核执行模型
 * ========================================================================
 *
 * Kernel launch syntax:  kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args)
 *
 * Thread hierarchy:
 *   Grid → Block (1D/2D/3D) → Thread (1D/2D/3D)
 *
 * Built-in variables:
 *   threadIdx.{x,y,z}  — thread index within block          [0, blockDim-1]
 *   blockIdx.{x,y,z}   — block index within grid             [0, gridDim-1]
 *   blockDim.{x,y,z}   — threads per block (same for all blocks)
 *   gridDim.{x,y,z}    — blocks per grid
 *
 * Global 1D thread index:   tid = blockIdx.x * blockDim.x + threadIdx.x
 * Global 2D thread index:   x = blockIdx.x*blockDim.x + threadIdx.x
 *                            y = blockIdx.y*blockDim.y + threadIdx.y
 * Global 3D thread index:   x,y,z similarly computed
 */

/* ------------------------------------------------------------------------
 * Occupancy — 占用率
 * ------------------------------------------------------------------------
 * Occupancy = active_warps / max_warps_per_SM
 * Limited by: registers/thread, shared memory/block, block size
 *
 * cudaOccupancyMaxPotentialBlockSize: compute optimal block size
 * cudaOccupancyMaxActiveBlocksPerMultiprocessor: max blocks/SM
 */

/**
 * Compute optimal 1D launch configuration for a kernel.
 * @param kernel_func     pointer to __global__ kernel function
 * @param block_size_out  [out] recommended block size
 * @param grid_size_out   [out] recommended grid size
 * @param num_elements    total number of work items
 * @return cudaError_t
 */
cudaError_t compute_launch_config_1d(
    const void *kernel_func,
    int        *block_size_out,
    int        *grid_size_out,
    int         num_elements);

/**
 * Compute 2D launch configuration (grid + block dimensions).
 * @param kernel_func  kernel function pointer
 * @param dim_x, dim_y problem dimensions
 * @param bx, by       [out] recommended block dims
 * @param gx, gy       [out] recommended grid dims
 */
cudaError_t compute_launch_config_2d(
    const void *kernel_func,
    int         dim_x, int dim_y,
    int        *bx, int *by,
    int        *gx, int *gy);

/**
 * Print occupancy information for a kernel with given block size
 * and per-thread register / per-block shared memory usage.
 */
cudaError_t occupancy_info(
    const void *kernel_func,
    int         block_size,
    int         dynamic_smem_bytes,
    int         registers_per_thread);

/* ------------------------------------------------------------------------
 * SIMT / Warp — 单指令多线程 / 线程束
 * ------------------------------------------------------------------------
 * Warp size = 32 threads (all NVIDIA GPUs)
 * SIMT: threads within a warp execute same instruction (lockstep)
 * Divergence: if-else within a warp → serialize both paths
 * warpSize built-in constant = 32
 */

/**
 * Return the warp lane ID of the calling thread.
 * (Inline PTX: %laneid)
 */
__device__ __forceinline__ unsigned lane_id(void);

/**
 * Return the warp index within the block.
 */
__device__ __forceinline__ unsigned warp_idx(void);

/**
 * Active mask of threads in current warp (Volta+ independent scheduling).
 */
__device__ __forceinline__ unsigned active_mask(void);

/* ------------------------------------------------------------------------
 * Concurrent Kernel Execution — 并发内核执行
 * ------------------------------------------------------------------------
 * Multiple kernels can run concurrently on the same GPU:
 *   - Use different CUDA streams (cudaStream_t)
 *   - Kernel launch is asynchronous by default
 *   - Maximum concurrent kernels limited by GPU architecture
 */

/**
 * Launch N copies of the same kernel concurrently using N streams.
 * Each stream gets 1/N of the total work.
 */
cudaError_t launch_concurrent_kernels(
    const void *kernel_func,
    int         num_streams,
    int         total_elements,
    void       *kernel_args[]);

/**
 * Query the maximum number of concurrent kernels supported by the device.
 */
int max_concurrent_kernels(int device);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_KERNEL_EXEC_H */
