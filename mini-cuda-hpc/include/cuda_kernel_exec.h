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

/* ------------------------------------------------------------------------
 * Kernel Timing — 内核计时
 * ------------------------------------------------------------------------
 * Measure kernel execution time with CUDA events.
 * Supports warm-up iterations to avoid cold-start effects.
 */

typedef struct {
    cudaEvent_t start;
    cudaEvent_t end;
    int         warmup_iters;
    int         measure_iters;
    double      total_ms;
    double      avg_ms;
    double      stddev_ms;
} KernelTiming;

/**
 * Initialize kernel timing context.
 * @param warmup  number of warm-up iterations (caches, driver overhead)
 * @param measure number of measurement iterations
 */
cudaError_t kernel_timing_init(
    KernelTiming *kt,
    int           warmup,
    int           measure);

/**
 * Record start event (call before kernel launch).
 */
cudaError_t kernel_timing_start(
    KernelTiming *kt,
    cudaStream_t  stream);

/**
 * Record end event and compute elapsed time (call after kernel launch).
 */
cudaError_t kernel_timing_stop(
    KernelTiming *kt,
    cudaStream_t  stream);

/**
 * Finalize timing: compute average and standard deviation across
 * all measured iterations.
 */
cudaError_t kernel_timing_finalize(KernelTiming *kt);

/**
 * Release timing resources.
 */
void kernel_timing_destroy(KernelTiming *kt);

/* ------------------------------------------------------------------------
 * Amdahl's Law Applied to GPU — GPU 上的阿姆达尔定律
 * ------------------------------------------------------------------------
 * Speedup = 1 / ((1 - P) + P/S)
 *   P  = fraction of work that can be parallelized on GPU
 *   S  = speedup of the parallel portion (GPU vs CPU)
 *
 * For GPU offloading:
 *   T_total = T_host + T_device + T_transfer
 *   T_host   = (1-P) × T_serial
 *   T_device = P × T_serial / S_gpu
 *   T_transfer = bytes / bandwidth
 *
 * Maximum speedup: S_max = 1 / (1-P)  (when S_gpu → ∞)
 */

/**
 * Compute GPU speedup according to Amdahl's Law.
 * @param p            fraction of work offloaded to GPU (0..1)
 * @param gpu_speedup  speedup factor of GPU over CPU for parallel portion
 * @return             overall speedup
 */
double amdahl_gpu_speedup(double p, double gpu_speedup);

/**
 * Compute the effective speedup including PCIe transfer overhead.
 * @param p              parallelizable fraction
 * @param gpu_speedup    GPU parallel speedup factor
 * @param transfer_ms    data transfer time (H2D + D2H) in ms
 * @param serial_ms      serial CPU time in ms
 * @return               effective speedup including transfer
 */
double amdahl_gpu_with_transfer(
    double p,
    double gpu_speedup,
    double transfer_ms,
    double serial_ms);

/* ------------------------------------------------------------------------
 * Roofline Model — 屋顶线模型 (L4: Performance Bounds)
 * ------------------------------------------------------------------------
 * Performance ceiling determined by:
 *   Compute-bound:   FLOPS ≤ Peak FLOPS
 *   Memory-bound:    FLOPS ≤ Peak Bandwidth × Arithmetic Intensity
 *
 * Arithmetic Intensity (AI) = FLOPS / bytes_transferred
 * Ridge Point = Peak FLOPS / Peak Bandwidth  (FLOPS/byte)
 *
 * If AI < ridge_point → memory-bound
 * If AI ≥ ridge_point → compute-bound
 */

typedef struct {
    double peak_gflops;       /* theoretical peak GFLOPS (float32) */
    double peak_gflops_fp64;  /* theoretical peak GFLOPS (float64) */
    double peak_bandwidth;    /* peak HBM bandwidth (GB/s) */
    double ridge_point_fp32;  /* ridge point for float32 (FLOPS/byte) */
    double ridge_point_fp64;  /* ridge point for float64 (FLOPS/byte) */
    int    sm_count;          /* number of SMs */
    int    sm_clock_mhz;      /* SM clock frequency (MHz) */
    int    mem_clock_mhz;     /* memory clock frequency (MHz) */
    int    mem_bus_width;     /* memory bus width (bits) */
} RooflineModel;

/**
 * Construct a roofline model for the current device.
 * Queries device properties to compute peak FLOPS and bandwidth.
 */
cudaError_t roofline_model_build(RooflineModel *rm);

/**
 * Analyze arithmetic intensity and determine compute/memory-bound.
 * @param rm        roofline model
 * @param flops     total FLOP count for the kernel
 * @param bytes     total bytes transferred to/from global memory
 * @param ai_out    [out] computed arithmetic intensity
 * @param bound_out [out] 0 = memory-bound, 1 = compute-bound (fp32), 2 = neither
 */
cudaError_t roofline_analyze(
    const RooflineModel *rm,
    long long            flops,
    long long            bytes,
    double              *ai_out,
    int                 *bound_out);

/**
 * Compute achievable FLOPS ceiling given arithmetic intensity.
 * @return achievable GFLOPS (capped by either compute or bandwidth)
 */
double roofline_achievable_gflops(
    const RooflineModel *rm,
    double               arithmetic_intensity);

/* ------------------------------------------------------------------------
 * Dynamic Parallelism — 动态并行 (L8: SM 3.5+)
 * ------------------------------------------------------------------------
 * Kernels can launch child kernels (cudaDeviceSynchronize on device).
 * Limits: max nesting depth = 24 (configurable), max pending launches = 2048.
 */

/**
 * Query if the current device supports dynamic parallelism (CDP).
 */
int dynamic_parallelism_supported(int device);

/**
 * Query maximum nesting depth for dynamic parallelism.
 */
int dynamic_parallelism_max_depth(int device);

/**
 * Kernel launch overhead estimation.
 * Call a sequence of empty kernels, measure total time, divide by count.
 * @param iterations  number of kernel launches to measure
 * @param overhead_us [out] per-kernel launch overhead in microseconds
 */
cudaError_t kernel_launch_overhead(int iterations, float *overhead_us);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_KERNEL_EXEC_H */
