#include "cuda_coop_group.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__device__ __forceinline__ void threadblock_sync(void)
{
    __syncthreads();
}

__device__ __forceinline__ unsigned warp_lane_id(void)
{
    unsigned lane;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}

__device__ __forceinline__ unsigned warp_idx_in_block(unsigned block_dim_x)
{
    return (threadIdx.x + threadIdx.y * block_dim_x +
            threadIdx.z * block_dim_x * blockDim.y) / 32;
}

__device__ __forceinline__ void warp_sync(void)
{
    /* On current hardware, warps are implicitly synchronous
     * after __syncwarp(). Volta+ needs explicit sync for
     * independent thread scheduling. */
    __syncwarp();
}

__device__ __forceinline__ float warp_reduce_sum(float val)
{
    unsigned mask = 0xFFFFFFFFu;

    val += __shfl_down_sync(mask, val, 16);
    val += __shfl_down_sync(mask, val, 8);
    val += __shfl_down_sync(mask, val, 4);
    val += __shfl_down_sync(mask, val, 2);
    val += __shfl_down_sync(mask, val, 1);

    return val;  /* valid only in lane 0; broadcast from there */
}

__device__ __forceinline__ float warp_scan_inclusive(float val)
{
    unsigned mask = 0xFFFFFFFFu;
    int lane = warp_lane_id();
    float tmp;

    tmp = __shfl_up_sync(mask, val, 1);
    if (lane >= 1) val += tmp;

    tmp = __shfl_up_sync(mask, val, 2);
    if (lane >= 2) val += tmp;

    tmp = __shfl_up_sync(mask, val, 4);
    if (lane >= 4) val += tmp;

    tmp = __shfl_up_sync(mask, val, 8);
    if (lane >= 8) val += tmp;

    tmp = __shfl_up_sync(mask, val, 16);
    if (lane >= 16) val += tmp;

    return val;
}

__device__ __forceinline__ float warp_broadcast(float val, int src_lane)
{
    unsigned mask = 0xFFFFFFFFu;
    return __shfl_sync(mask, val, src_lane);
}

__device__ __forceinline__ int warp_any(int predicate)
{
    unsigned mask = 0xFFFFFFFFu;
    return __any_sync(mask, predicate);
}

__device__ __forceinline__ int warp_all(int predicate)
{
    unsigned mask = 0xFFFFFFFFu;
    return __all_sync(mask, predicate);
}

__device__ __forceinline__ unsigned warp_ballot(int predicate)
{
    unsigned mask = 0xFFFFFFFFu;
    return __ballot_sync(mask, predicate);
}

cudaError_t check_cooperative_launch(
    const void *kernel,
    int         block_size,
    int         dynamic_smem_bytes)
{
    int supported;
    cudaError_t err;

    err = cudaDeviceGetAttribute(&supported,
        cudaDevAttrCooperativeLaunch, 0);

    if (err != cudaSuccess) return err;
    if (!supported) return cudaErrorNotSupported;

    {
        int num_blocks;
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &num_blocks, kernel, block_size, dynamic_smem_bytes);

        if (err != cudaSuccess) return err;
        if (num_blocks <= 0) return cudaErrorInvalidConfiguration;
    }

    return cudaSuccess;
}

cudaError_t cooperative_kernel_launch(
    const void *kernel,
    int         grid_blocks,
    int         block_threads,
    int         smem_bytes,
    cudaStream_t stream,
    void       *kernel_args[])
{
    cudaLaunchParams params;
    int num_sms;
    cudaError_t err;

    err = cudaDeviceGetAttribute(&num_sms,
        cudaDevAttrMultiProcessorCount, 0);
    if (err != cudaSuccess) return err;

    params.func = kernel;
    params.gridDim = dim3(grid_blocks, 1, 1);
    params.blockDim = dim3(block_threads, 1, 1);
    params.sharedMem = smem_bytes;
    params.stream = stream;
    params.args = kernel_args;

    return cudaLaunchCooperativeKernel(&params);
}

cudaError_t wmma_matmul(
    const void *a,
    const void *b,
    void       *c,
    int         m,
    int         n,
    int         k)
{
    /*
     * WMMA requires C++ nvcuda::wmma namespace and SM 7.0+.
     * Here we provide the wrapper; the actual kernel using
     * wmma::load_matrix_sync / wmma::mma_sync / wmma::store_matrix_sync
     * must be written in a .cu file compiled with nvcc.
     *
     * Pseudocode:
     *   wmma::fragment<...> a_frag, b_frag, c_frag;
     *   wmma::load_matrix_sync(a_frag, a, lda);
     *   wmma::load_matrix_sync(b_frag, b, ldb);
     *   wmma::fill_fragment(c_frag, 0.0f);
     *   wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
     *   wmma::store_matrix_sync(c, c_frag, ldc, wmma::mem_row_major);
     */
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;

    return cudaErrorNotSupported;
}

int wmma_is_supported(void)
{
    int major, minor, device;
    cudaError_t err;

    err = cudaGetDevice(&device);
    if (err != cudaSuccess) return 0;

    err = cudaDeviceGetAttribute(&major,
        cudaDevAttrComputeCapabilityMajor, device);
    if (err != cudaSuccess) return 0;

    err = cudaDeviceGetAttribute(&minor,
        cudaDevAttrComputeCapabilityMinor, device);
    if (err != cudaSuccess) return 0;

    return (major >= 7) ? 1 : 0;
}

int mig_is_supported(int device)
{
    int mig_enabled = 0;
    cudaError_t err;

    err = cudaDeviceGetAttribute(&mig_enabled,
        cudaDevAttrMigDevice, device);

    if (err != cudaSuccess) return 0;
    return mig_enabled;
}

int mps_is_configured(int device)
{
    int mps = 0;
    cudaError_t err;

    err = cudaDeviceGetAttribute(&mps,
        cudaDevAttrMultiGpuBoardGroupID, device);

    (void)err;

    {
        const char *env;
        env = getenv("CUDA_MPS_PIPE_DIRECTORY");
        if (env && env[0] != '\0') return 1;

        env = getenv("CUDA_MPS_LOG_DIRECTORY");
        if (env && env[0] != '\0') return 1;
    }

    return 0;
}
