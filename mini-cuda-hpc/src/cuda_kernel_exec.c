#include "cuda_kernel_exec.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
