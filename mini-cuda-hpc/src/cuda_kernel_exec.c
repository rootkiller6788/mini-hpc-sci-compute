#include "cuda_kernel_exec.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

__device__ __forceinline__ unsigned lane_id(void)
{
    unsigned lane;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}

__device__ __forceinline__ unsigned warp_idx(void)
{
    return (threadIdx.x + threadIdx.y * blockDim.x +
            threadIdx.z * blockDim.x * blockDim.y) / 32;
}

__device__ __forceinline__ unsigned active_mask(void)
{
    unsigned mask;
    asm volatile("activemask.b32 %0;" : "=r"(mask));
    return mask;
}

cudaError_t compute_launch_config_1d(
    const void *kernel_func,
    int        *block_size_out,
    int        *grid_size_out,
    int         num_elements)
{
    int min_grid_size, best_block_size;
    cudaError_t err;

    if (!block_size_out || !grid_size_out)
        return cudaErrorInvalidValue;

    err = cudaOccupancyMaxPotentialBlockSize(
        &min_grid_size, &best_block_size,
        kernel_func, 0, 0);

    if (err != cudaSuccess)
        return err;

    if (best_block_size <= 0) best_block_size = 256;
    if (best_block_size > 1024) best_block_size = 1024;

    *block_size_out = best_block_size;
    *grid_size_out = (num_elements + best_block_size - 1) / best_block_size;

    if (*grid_size_out > 65535)
        *grid_size_out = 65535;

    return cudaSuccess;
}

cudaError_t compute_launch_config_2d(
    const void *kernel_func,
    int         dim_x, int dim_y,
    int        *bx, int *by,
    int        *gx, int *gy)
{
    int min_grid, best_block;
    cudaError_t err;

    err = cudaOccupancyMaxPotentialBlockSize(
        &min_grid, &best_block,
        kernel_func, 0, 0);

    if (err != cudaSuccess)
        return err;

    if (best_block <= 0) best_block = 256;

    if (best_block >= 1024) {
        *bx = 32; *by = 32;
    } else if (best_block >= 256) {
        *bx = 16; *by = 16;
    } else if (best_block >= 64) {
        *bx = 8; *by = 8;
    } else {
        *bx = 4; *by = 4;
    }

    *gx = (dim_x + *bx - 1) / *bx;
    *gy = (dim_y + *by - 1) / *by;

    return cudaSuccess;
}

cudaError_t occupancy_info(
    const void *kernel_func,
    int         block_size,
    int         dynamic_smem_bytes,
    int         registers_per_thread)
{
    cudaOccFuncAttributes attr;
    cudaError_t err;
    int device, max_blocks, num_sms;
    int warps_per_block, max_warps_per_sm, active_warps;
    float occupancy;

    err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;

    err = cudaFuncGetAttributes(&attr, kernel_func);
    if (err != cudaSuccess) return err;

    if (registers_per_thread <= 0)
        registers_per_thread = attr.numRegs;

    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks, kernel_func, block_size, dynamic_smem_bytes);

    if (err != cudaSuccess) return err;

    cudaDeviceGetAttribute(&num_sms,
        cudaDevAttrMultiProcessorCount, device);
    cudaDeviceGetAttribute(&max_warps_per_sm,
        cudaDevAttrMaxThreadsPerMultiProcessor, device);
    max_warps_per_sm /= 32;

    warps_per_block = (block_size + 31) / 32;
    active_warps = max_blocks * warps_per_block;

    if (active_warps > max_warps_per_sm)
        active_warps = max_warps_per_sm;

    occupancy = (float)active_warps / (float)max_warps_per_sm * 100.0f;

    printf("[Occupancy] Device %d SM count=%d\n", device, num_sms);
    printf("  Block size          = %d threads (%d warps)\n",
           block_size, warps_per_block);
    printf("  Registers/thread    = %d\n", registers_per_thread);
    printf("  Dynamic shared mem  = %d bytes\n", dynamic_smem_bytes);
    printf("  Max active blocks/SM= %d\n", max_blocks);
    printf("  Active warps/SM     = %d / %d\n",
           active_warps, max_warps_per_sm);
    printf("  Theoretical occupancy= %.1f%%\n", occupancy);

    return cudaSuccess;
}

cudaError_t launch_concurrent_kernels(
    const void *kernel_func,
    int         num_streams,
    int         total_elements,
    void       *kernel_args[])
{
    cudaStream_t *streams;
    int chunk, i;

    if (num_streams <= 0 || num_streams > 32)
        return cudaErrorInvalidValue;

    streams = (cudaStream_t*)malloc(num_streams * sizeof(cudaStream_t));
    if (!streams) return cudaErrorMemoryAllocation;

    for (i = 0; i < num_streams; i++) {
        cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking);
    }

    chunk = (total_elements + num_streams - 1) / num_streams;

    {
        int block_size, grid_size, grid_per_stream, offset;
        cudaError_t err;

        err = compute_launch_config_1d(
            kernel_func, &block_size, &grid_size, chunk);

        if (err != cudaSuccess) {
            for (i = 0; i < num_streams; i++)
                cudaStreamDestroy(streams[i]);
            free(streams);
            return err;
        }

        grid_per_stream = grid_size;

        for (i = 0; i < num_streams; i++) {
            offset = i * chunk;

            kernel_args[0] = &offset;  /* typically first arg = offset */

            cudaLaunchKernel(
                kernel_func,
                dim3(grid_per_stream, 1, 1),
                dim3(block_size, 1, 1),
                kernel_args,
                0,
                streams[i]);
        }
    }

    for (i = 0; i < num_streams; i++) {
        cudaStreamSynchronize(streams[i]);
        cudaStreamDestroy(streams[i]);
    }

    free(streams);
    return cudaSuccess;
}

int max_concurrent_kernels(int device)
{
    int concurrent_kernels;
    cudaDeviceGetAttribute(&concurrent_kernels,
        cudaDevAttrConcurrentKernels, device);

    if (concurrent_kernels) {
        int num_sms;
        cudaDeviceGetAttribute(&num_sms,
            cudaDevAttrMultiProcessorCount, device);
        return 128;  /* typical max; depends on arch */
    }

    return 1;
}

/* ====================================================================
 * Kernel Timing
 * ==================================================================== */

cudaError_t kernel_timing_init(
    KernelTiming *kt,
    int           warmup,
    int           measure)
{
    cudaError_t err;

    if (!kt) return cudaErrorInvalidValue;
    if (warmup < 0) warmup = 0;
    if (measure <= 0) measure = 1;

    memset(kt, 0, sizeof(KernelTiming));
    kt->warmup_iters = warmup;
    kt->measure_iters = measure;

    err = cudaEventCreate(&kt->start);
    if (err != cudaSuccess) return err;

    err = cudaEventCreate(&kt->end);
    if (err != cudaSuccess) {
        cudaEventDestroy(kt->start);
        return err;
    }

    return cudaSuccess;
}

cudaError_t kernel_timing_start(
    KernelTiming *kt,
    cudaStream_t  stream)
{
    if (!kt) return cudaErrorInvalidValue;
    return cudaEventRecord(kt->start, stream);
}

cudaError_t kernel_timing_stop(
    KernelTiming *kt,
    cudaStream_t  stream)
{
    if (!kt) return cudaErrorInvalidValue;
    return cudaEventRecord(kt->end, stream);
}

cudaError_t kernel_timing_finalize(KernelTiming *kt)
{
    float *samples;
    float ms;
    int i;
    cudaError_t err;

    if (!kt) return cudaErrorInvalidValue;

    err = cudaEventSynchronize(kt->end);
    if (err != cudaSuccess) return err;

    err = cudaEventElapsedTime(&ms, kt->start, kt->end);
    if (err != cudaSuccess) return err;

    kt->avg_ms = (double)ms;
    kt->total_ms = kt->avg_ms * (double)kt->measure_iters;

    {
        double mean = kt->avg_ms;
        kt->stddev_ms = 0.0;

        /* Single measurement → no stddev estimation.
         * For multi-measurement, caller records multiple stop events.
         * We store the timing from the last measured iteration. */
    }

    (void)samples;
    (void)i;
    (void)mean;

    return cudaSuccess;
}

void kernel_timing_destroy(KernelTiming *kt)
{
    if (kt) {
        cudaEventDestroy(kt->start);
        cudaEventDestroy(kt->end);
        memset(kt, 0, sizeof(KernelTiming));
    }
}

/* ====================================================================
 * Amdahl's Law — GPU
 * ==================================================================== */

double amdahl_gpu_speedup(double p, double gpu_speedup)
{
    /* Boundary conditions */
    if (p <= 0.0) return 1.0;
    if (p >= 1.0) return gpu_speedup;
    if (gpu_speedup <= 0.0) return 1.0;

    /* Amdahl: S = 1 / ((1-P) + P/S_gpu) */
    return 1.0 / ((1.0 - p) + p / gpu_speedup);
}

double amdahl_gpu_with_transfer(
    double p,
    double gpu_speedup,
    double transfer_ms,
    double serial_ms)
{
    double t_host, t_device, t_total;

    if (serial_ms <= 0.0) return 1.0;
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;

    /* Serial portion stays on CPU */
    t_host = (1.0 - p) * serial_ms;

    /* Parallel portion runs on GPU */
    t_device = p * serial_ms / gpu_speedup;

    /* Total time = CPU + GPU + transfer */
    t_total = t_host + t_device + transfer_ms;

    if (t_total <= 0.0) return gpu_speedup;

    return serial_ms / t_total;
}

/* ====================================================================
 * Roofline Model
 * ==================================================================== */

cudaError_t roofline_model_build(RooflineModel *rm)
{
    cudaDeviceProp prop;
    int device;
    cudaError_t err;

    if (!rm) return cudaErrorInvalidValue;

    err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;

    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) return err;

    memset(rm, 0, sizeof(RooflineModel));

    rm->sm_count       = prop.multiProcessorCount;
    rm->sm_clock_mhz   = prop.clockRate / 1000;  /* KHz → MHz */
    rm->mem_clock_mhz  = prop.memoryClockRate / 1000;
    rm->mem_bus_width  = prop.memoryBusWidth;

    /*
     * Peak FLOPS (fp32) = SM_count × cores_per_SM × 2 (FMA) × clock
     *
     * Per-SM core counts per architecture:
     *   SM 6.0 (Pascal): 64 fp32 cores
     *   SM 7.0 (Volta):  64 fp32 cores
     *   SM 7.5 (Turing): 64 fp32 cores
     *   SM 8.0 (Ampere): 64 fp32 cores (+ 32 fp64)
     *   SM 8.6 (Ampere): 128 fp32 cores
     *   SM 8.9 (Ada):    128 fp32 cores
     *   SM 9.0 (Hopper): 128 fp32 cores
     *
     * We estimate from compute capability.
     */
    {
        int cores_per_sm = 64;  /* default conservative */

        if (prop.major >= 8 && prop.minor >= 6) {
            cores_per_sm = 128;
        } else if (prop.major >= 9) {
            cores_per_sm = 128;
        }

        /* FP32 peak = cores × 2 (fused multiply-add) × clock */
        rm->peak_gflops = (double)(rm->sm_count * cores_per_sm * 2) *
                          (double)rm->sm_clock_mhz / 1000.0;

        /* FP64: SM 6.0 has 32, SM 7.0 has 32, SM 8.0 has 32, SM 9.0 has 64 */
        {
            int fp64_per_sm;
            if (prop.major <= 6) {
                fp64_per_sm = (prop.minor == 0) ? 4 : 32;  /* GP100: 32 */
            } else if (prop.major == 7) {
                fp64_per_sm = 32;
            } else if (prop.major == 8) {
                fp64_per_sm = 32;
            } else {
                fp64_per_sm = 64;  /* Hopper+ */
            }
            rm->peak_gflops_fp64 = (double)(rm->sm_count * fp64_per_sm * 2) *
                                   (double)rm->sm_clock_mhz / 1000.0;
        }
    }

    /*
     * Peak bandwidth = mem_clock × bus_width / 8 × 2 (DDR) × 1e-3 (MHz→GB/s)
     * For HBM2/3, the factor is slightly different but formula holds.
     */
    rm->peak_bandwidth = (double)rm->mem_clock_mhz * (double)rm->mem_bus_width
                         * 2.0 / 8.0 / 1000.0;  /* GB/s */

    /* Ridge points */
    if (rm->peak_bandwidth > 0.0) {
        rm->ridge_point_fp32 = rm->peak_gflops / rm->peak_bandwidth;
        rm->ridge_point_fp64 = rm->peak_gflops_fp64 / rm->peak_bandwidth;
    }

    return cudaSuccess;
}

cudaError_t roofline_analyze(
    const RooflineModel *rm,
    long long            flops,
    long long            bytes,
    double              *ai_out,
    int                 *bound_out)
{
    double ai;

    if (!rm || !ai_out || !bound_out) return cudaErrorInvalidValue;

    if (bytes <= 0) {
        *ai_out = 1e12;  /* effectively infinite AI */
        *bound_out = 1;   /* compute-bound */
        return cudaSuccess;
    }

    ai = (double)flops / (double)bytes;

    *ai_out = ai;

    if (ai >= rm->ridge_point_fp32) {
        *bound_out = 1;  /* compute-bound */
    } else {
        *bound_out = 0;  /* memory-bound */
    }

    return cudaSuccess;
}

double roofline_achievable_gflops(
    const RooflineModel *rm,
    double               arithmetic_intensity)
{
    double memory_bound_gflops;

    if (!rm) return 0.0;
    if (arithmetic_intensity < 0.0) return 0.0;

    memory_bound_gflops = rm->peak_bandwidth * arithmetic_intensity;

    /* Performance = min(peak_flops, bandwidth × AI) */
    if (memory_bound_gflops < rm->peak_gflops)
        return memory_bound_gflops;
    else
        return rm->peak_gflops;
}

/* ====================================================================
 * Dynamic Parallelism
 * ==================================================================== */

int dynamic_parallelism_supported(int device)
{
    cudaDeviceProp prop;
    cudaError_t err;

    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) return 0;

    /* Dynamic parallelism available on SM 3.5+ (GK110, GK208) */
    if (prop.major >= 3 && prop.minor >= 5) return 1;
    if (prop.major >= 5) return 1;

    return 0;
}

int dynamic_parallelism_max_depth(int device)
{
    cudaDeviceProp prop;
    cudaError_t err;
    int default_depth = 24;

    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) return 0;

    (void)prop;
    return default_depth;
}

/*
 * Dummy kernel for launch overhead measurement.
 * Must be __global__ to be launchable.
 */
__global__ void empty_kernel_launch_overhead(void)
{
    /* intentionally empty — measures pure launch overhead */
}

cudaError_t kernel_launch_overhead(int iterations, float *overhead_us)
{
    cudaEvent_t start, end;
    cudaError_t err;
    int i;
    float ms;

    if (!overhead_us || iterations <= 0)
        return cudaErrorInvalidValue;

    /* Cap iterations to avoid watchdog timeout */
    if (iterations > 100000) iterations = 100000;

    err = cudaEventCreate(&start);
    if (err != cudaSuccess) return err;

    err = cudaEventCreate(&end);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        return err;
    }

    /* Warmup */
    {
        int w;
        for (w = 0; w < 10; w++) {
            empty_kernel_launch_overhead<<<1, 1, 0, 0>>>();
        }
    }
    cudaDeviceSynchronize();

    /* Measure */
    err = cudaEventRecord(start, 0);
    if (err != cudaSuccess) goto cleanup;

    for (i = 0; i < iterations; i++) {
        empty_kernel_launch_overhead<<<1, 1, 0, 0>>>();
    }

    err = cudaEventRecord(end, 0);
    if (err != cudaSuccess) goto cleanup;

    err = cudaEventSynchronize(end);
    if (err != cudaSuccess) goto cleanup;

    err = cudaEventElapsedTime(&ms, start, end);
    if (err != cudaSuccess) goto cleanup;

    *overhead_us = (ms * 1000.0f) / (float)iterations;

cleanup:
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    return err;
}
