#include "cuda_kernel_exec.h"
#include "cuda_mem_model.h"
#include "cuda_coop_group.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

/*
 * Parallel Reduction Demo
 *
 * Implements multiple reduction strategies for sum:
 *   1. Naive interleaved addressing (warp divergence)
 *   2. Sequential addressing (no bank conflicts)
 *   3. Warp-synchronous (shuffle-based, no shared memory)
 *   4. Multi-block two-pass reduction (large arrays)
 *
 * Reduction is a fundamental HPC primitive used in:
 *   - Dot product, norm calculation
 *   - Histogram, max/min finding
 *   - All ML: loss computation, gradient norms
 */

#define MAX_BLOCK_SIZE  1024
#define WARP_SIZE       32

/* -----------------------------------------------------------------------
 * Kernel 1: Naive reduction (interleaved addressing)
 * Suffers from warp divergence and bank conflicts.
 * --------------------------------------------------------------------- */
__global__ void reduce_naive(float *data, float *result, int n)
{
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * (blockDim.x * 2) + tid;

    smem[tid] = 0.0f;

    if (idx < n)
        smem[tid] = data[idx];

    if (idx + blockDim.x < n)
        smem[tid] += data[idx + blockDim.x];

    __syncthreads();

    {
        unsigned s;
        for (s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                smem[tid] += smem[tid + s];
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        result[blockIdx.x] = smem[0];
    }
}

/* -----------------------------------------------------------------------
 * Kernel 2: Sequential addressing reduction
 * Avoids bank conflicts by accessing consecutive elements.
 * --------------------------------------------------------------------- */
__global__ void reduce_sequential(float *data, float *result, int n)
{
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * (blockDim.x * 2) + tid;
    int grid_stride = gridDim.x * blockDim.x * 2;

    smem[tid] = 0.0f;

    {
        int i = idx;
        while (i < n) {
            smem[tid] += data[i];
            if (i + blockDim.x < n)
                smem[tid] += data[i + blockDim.x];
            i += grid_stride;
        }
    }

    __syncthreads();

    {
        unsigned s;
        for (s = blockDim.x / 2; s > WARP_SIZE; s >>= 1) {
            if (tid < s) {
                smem[tid] += smem[tid + s];
            }
            __syncthreads();
        }
    }

    if (tid < WARP_SIZE) {
        float val = smem[tid];

        val += __shfl_down_sync(0xFFFFFFFFu, val, 16);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 8);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 1);

        if (tid == 0) {
            result[blockIdx.x] = val;
        }
    }
}

/* -----------------------------------------------------------------------
 * Kernel 3: Warp-synchronous (shuffle-only) reduction
 * No shared memory needed; pure register + warp shuffle.
 * Each warp reduces independently; final warp-level reduction.
 * --------------------------------------------------------------------- */
__global__ void reduce_warp_shuffle(float *data, float *result, int n)
{
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int lane = tid & (WARP_SIZE - 1);
    int warp_id = tid / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    float val = 0.0f;

    {
        int i = idx;
        while (i < n) {
            val += data[i];
            i += gridDim.x * blockDim.x;
        }
    }

    /* Warp-level reduction */
    {
        unsigned mask = 0xFFFFFFFFu;

        val += __shfl_down_sync(mask, val, 16);
        val += __shfl_down_sync(mask, val, 8);
        val += __shfl_down_sync(mask, val, 4);
        val += __shfl_down_sync(mask, val, 2);
        val += __shfl_down_sync(mask, val, 1);
    }

    __shared__ float warp_sums[32];

    if (lane == 0) {
        warp_sums[warp_id] = val;
    }

    __syncthreads();

    /* Final reduction across warps */
    if (warp_id == 0) {
        val = (tid < num_warps) ? warp_sums[tid] : 0.0f;

        val += __shfl_down_sync(0xFFFFFFFFu, val, 16);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 8);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 1);

        if (tid == 0) {
            result[blockIdx.x] = val;
        }
    }
}

/* -----------------------------------------------------------------------
 * Reduction dispatcher: selects best kernel based on problem size.
 * --------------------------------------------------------------------- */
cudaError_t reduce_sum(
    float  *d_data,
    float  *d_result,
    int     n,
    double *elapsed_ms)
{
    int block_size, grid_size;
    cudaEvent_t start, end;
    cudaError_t err;

    (void)d_data; (void)d_result; (void)n; (void)elapsed_ms;

    if (n <= 0) return cudaErrorInvalidValue;

    if (n >= 1 << 20)
        block_size = 512;
    else if (n >= 1 << 12)
        block_size = 256;
    else
        block_size = 128;

    if (block_size > MAX_BLOCK_SIZE)
        block_size = MAX_BLOCK_SIZE;

    grid_size = (n + block_size * 2 - 1) / (block_size * 2);

    if (grid_size > 65535) grid_size = 65535;

    cudaEventCreate(&start);
    cudaEventCreate(&end);

    cudaEventRecord(start, 0);

    {
        int smem = block_size * sizeof(float);

        reduce_sequential<<<grid_size, block_size, smem>>>(
            d_data, d_result, n);

        if (grid_size > 1) {
            int passes = 0;
            int remaining = grid_size;

            while (remaining > 1) {
                int next_grid = (remaining + block_size * 2 - 1) /
                                (block_size * 2);

                reduce_sequential<<<next_grid, block_size, smem>>>(
                    d_result, d_result, remaining);

                remaining = next_grid;
                passes++;
            }
        }
    }

    cudaEventRecord(end, 0);
    cudaEventSynchronize(end);

    {
        float ms;
        cudaEventElapsedTime(&ms, start, end);
        if (elapsed_ms) *elapsed_ms = (double)ms;
    }

    cudaEventDestroy(start);
    cudaEventDestroy(end);

    err = cudaGetLastError();
    return err;
}

int main(void)
{
    int n_sizes[] = {1<<10, 1<<16, 1<<20, 1<<24};
    int num_tests = sizeof(n_sizes) / sizeof(n_sizes[0]);
    int t;
    cudaEvent_t start, end;
    float ms;

    printf("=== Parallel Reduction Demo ===\n\n");

    {
        int dev;
        cudaGetDevice(&dev);
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, dev);
        printf("Device: %s\n", prop.name);
        printf("Max shared mem/block: %zu KB\n",
               prop.sharedMemPerBlock / 1024);
        printf("Max threads/block: %d\n", prop.maxThreadsPerBlock);
    }

    printf("\n%-10s %12s %16s %16s %14s\n",
           "N", "Method", "Time(ms)", "Bandwidth(GB/s)", "Result");
    printf("--------------------------------------------------------"
           "--------------------\n");

    for (t = 0; t < num_tests; t++) {
        int n = n_sizes[t];
        size_t bytes = (size_t)n * sizeof(float);
        float *h_data, *h_result, *d_data, *d_result;
        float serial_sum, gpu_sum;
        int method;

        h_data   = (float*)malloc(bytes);
        h_result = (float*)malloc(sizeof(float));

        if (!h_data || !h_result) continue;

        {
            int i;
            serial_sum = 0.0f;
            for (i = 0; i < n; i++) {
                float val = cosf((float)i * 0.001f) + 1.0f;
                h_data[i] = val;
                serial_sum += val;
            }
        }

        cudaMalloc(&d_data, bytes);
        cudaMalloc(&d_result, sizeof(float) * ((n / 1024) + 2));

        cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice);

        /* Method: sequential reduction */
        {
            int block_size = 256;
            int grid_size  = (n + block_size * 2 - 1) / (block_size * 2);
            int smem = block_size * (int)sizeof(float);

            if (grid_size > 65535) grid_size = 65535;

            cudaEventCreate(&start);
            cudaEventCreate(&end);

            cudaEventRecord(start, 0);

            reduce_sequential<<<grid_size, block_size, smem>>>(
                d_data, d_result, n);

            {
                int remaining = grid_size;

                while (remaining > 1) {
                    int next_grid = (remaining + block_size * 2 - 1) /
                                    (block_size * 2);

                    reduce_sequential<<<next_grid, block_size, smem>>>(
                        d_result, d_result, remaining);

                    remaining = next_grid;
                }
            }

            cudaEventRecord(end, 0);
            cudaEventSynchronize(end);
            cudaEventElapsedTime(&ms, start, end);

            cudaMemcpy(&gpu_sum, d_result, sizeof(float),
                       cudaMemcpyDeviceToHost);

            {
                float gbs = (float)(bytes + n * sizeof(float)) /
                            (ms / 1000.0f) / 1e9f;

                printf("%-10d %12s %16.3f %16.3f %14.6f\n",
                       n, "sequential", ms, gbs, gpu_sum);
            }

            cudaEventDestroy(start);
            cudaEventDestroy(end);
        }

        /* Method: warp shuffle */
        {
            int block_size = 256;
            int num_warps = block_size / WARP_SIZE;
            int grid_size  = (n + block_size - 1) / block_size;

            if (grid_size > 65535) grid_size = 65535;

            cudaEventCreate(&start);
            cudaEventCreate(&end);

            cudaEventRecord(start, 0);

            reduce_warp_shuffle<<<grid_size, block_size>>>(
                d_data, d_result, n);

            {
                int remaining = grid_size;

                while (remaining > 1) {
                    int next_grid = (remaining + block_size - 1) /
                                    block_size;

                    reduce_warp_shuffle<<<next_grid, block_size>>>(
                        d_result, d_result, remaining);

                    remaining = next_grid;
                }
            }

            cudaEventRecord(end, 0);
            cudaEventSynchronize(end);
            cudaEventElapsedTime(&ms, start, end);

            cudaMemcpy(&gpu_sum, d_result, sizeof(float),
                       cudaMemcpyDeviceToHost);

            {
                float gbs = (float)(bytes + n * sizeof(float)) /
                            (ms / 1000.0f) / 1e9f;

                printf("%-10d %12s %16.3f %16.3f %14.6f\n",
                       n, "warp-shuffle", ms, gbs, gpu_sum);
            }

            cudaEventDestroy(start);
            cudaEventDestroy(end);
        }

        {
            float diff = fabsf(gpu_sum - serial_sum) /
                         (fabsf(serial_sum) + 1e-10f);

            (void)diff;
        }

        cudaFree(d_data);
        cudaFree(d_result);

        free(h_data);
        free(h_result);
    }

    printf("\n--- Occupancy Analysis ---\n");
    {
        int block = 256;
        int smem = block * (int)sizeof(float);

        occupancy_info((const void*)reduce_sequential, block, smem, 0);
    }

    printf("\n=== Summary ===\n");
    printf("Sequential addressing:  optimal for coalesced access + "
           "warp-level final reduction\n");
    printf("Warp shuffle:           avoids shared memory, "
           "higher occupancy, best for small blocks\n");

    return 0;
}
