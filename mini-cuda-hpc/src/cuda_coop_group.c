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

/* ====================================================================
 * Atomic Float/Double Add (via CAS loop)
 *
 * GPU native atomicAdd supports float only on SM 6.0+ (Pascal).
 * For earlier architectures or double, we use atomicCAS loop.
 * ==================================================================== */

__device__ __forceinline__ float atomicAdd_float(float *addr, float val)
{
    float old, assumed, new_val;

    old = *addr;
    do {
        assumed = old;
        new_val = assumed + val;
        old = atomicCAS((int*)addr,
                        __float_as_int(assumed),
                        __float_as_int(new_val));
    } while (__float_as_int(old) != __float_as_int(assumed));

    return old;
}

__device__ __forceinline__ double atomicAdd_double(double *addr, double val)
{
    double old, assumed, new_val;

    old = *addr;
    do {
        assumed = old;
        new_val = assumed + val;
        old = atomicCAS((unsigned long long*)addr,
                        __double_as_longlong(assumed),
                        __double_as_longlong(new_val));
    } while (__double_as_longlong(old) != __double_as_longlong(assumed));

    return old;
}

/* ====================================================================
 * Histogram Kernel (atomicAdd on global memory)
 * ==================================================================== */

__global__ void histogram_kernel(
    const float *data,
    int         *hist,
    int          n,
    int          n_bins)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= n || n_bins <= 0) return;

    {
        float val = data[tid];
        float min_val = 0.0f;
        float max_val = 1.0f;
        int bin;

        if (val < min_val) val = min_val;
        if (val > max_val) val = max_val;

        bin = (int)((val - min_val) / (max_val - min_val) * (float)(n_bins - 1));

        if (bin < 0) bin = 0;
        if (bin >= n_bins) bin = n_bins - 1;

        atomicAdd(&hist[bin], 1);
    }
}

/* ====================================================================
 * Block-Level Reduction (shared memory tree reduction)
 *
 * Pattern: sequential addressing for conflict-free access,
 * then warp-level shuffle for final 32 elements.
 * ==================================================================== */

__device__ __forceinline__ float block_reduce_sum(
    float val,
    float *smem)
{
    int tid = threadIdx.x;
    unsigned s;

    smem[tid] = val;
    __syncthreads();

    /* Tree reduction: stride halves each step */
    for (s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    /* Final warp-level reduction */
    if (tid < 32) {
        unsigned mask = 0xFFFFFFFFu;
        val = smem[tid];

        val += __shfl_down_sync(mask, val, 16);
        val += __shfl_down_sync(mask, val, 8);
        val += __shfl_down_sync(mask, val, 4);
        val += __shfl_down_sync(mask, val, 2);
        val += __shfl_down_sync(mask, val, 1);

        if (tid == 0) {
            smem[0] = val;
        }
    }

    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(
    float val,
    float *smem)
{
    int tid = threadIdx.x;
    unsigned s;

    smem[tid] = val;
    __syncthreads();

    for (s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            if (smem[tid + s] > smem[tid])
                smem[tid] = smem[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        unsigned mask = 0xFFFFFFFFu;
        val = smem[tid];

        {
            float tmp;
            tmp = __shfl_down_sync(mask, val, 16);
            if (tmp > val) val = tmp;
            tmp = __shfl_down_sync(mask, val, 8);
            if (tmp > val) val = tmp;
            tmp = __shfl_down_sync(mask, val, 4);
            if (tmp > val) val = tmp;
            tmp = __shfl_down_sync(mask, val, 2);
            if (tmp > val) val = tmp;
            tmp = __shfl_down_sync(mask, val, 1);
            if (tmp > val) val = tmp;
        }

        if (tid == 0) smem[0] = val;
    }

    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_min(
    float val,
    float *smem)
{
    int tid = threadIdx.x;
    unsigned s;

    smem[tid] = val;
    __syncthreads();

    for (s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            if (smem[tid + s] < smem[tid])
                smem[tid] = smem[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        unsigned mask = 0xFFFFFFFFu;
        val = smem[tid];

        {
            float tmp;
            tmp = __shfl_down_sync(mask, val, 16);
            if (tmp < val) val = tmp;
            tmp = __shfl_down_sync(mask, val, 8);
            if (tmp < val) val = tmp;
            tmp = __shfl_down_sync(mask, val, 4);
            if (tmp < val) val = tmp;
            tmp = __shfl_down_sync(mask, val, 2);
            if (tmp < val) val = tmp;
            tmp = __shfl_down_sync(mask, val, 1);
            if (tmp < val) val = tmp;
        }

        if (tid == 0) smem[0] = val;
    }

    __syncthreads();
    return smem[0];
}

/* ====================================================================
 * Welford's Online Algorithm for Mean and Variance
 *
 * Welford (1962): single-pass, numerically stable.
 *   M1 = x1
 *   Mk = M_{k-1} + (x_k - M_{k-1}) / k
 *   S1 = 0
 *   Sk = S_{k-1} + (x_k - M_{k-1})(x_k - M_k)
 *
 * For parallel computation: merge partial means and variances.
 * ==================================================================== */

__device__ __forceinline__ void block_welford_meanvar(
    float  val,
    float *smem,
    float *mean,
    float *var)
{
    int tid = threadIdx.x;
    int n = blockDim.x;

    /* Store values in shared memory */
    smem[tid] = val;
    __syncthreads();

    /* Tree reduction for sum and sum-of-squares */
    {
        unsigned s;
        for (s = n / 2; s > 32; s >>= 1) {
            if (tid < s) {
                smem[tid] += smem[tid + s];
            }
            __syncthreads();
        }
    }

    if (tid < 32) {
        unsigned mask = 0xFFFFFFFFu;
        float sum = smem[tid];

        sum += __shfl_down_sync(mask, sum, 16);
        sum += __shfl_down_sync(mask, sum, 8);
        sum += __shfl_down_sync(mask, sum, 4);
        sum += __shfl_down_sync(mask, sum, 2);
        sum += __shfl_down_sync(mask, sum, 1);

        if (tid == 0) {
            float m = sum / (float)n;
            *mean = m;

            /* Second pass for variance */
            /* Store mean back for variance computation */
            smem[0] = m;
        }
    }

    __syncthreads();

    {
        float m = smem[0];
        float diff = val - m;
        smem[tid] = diff * diff;
    }

    __syncthreads();

    /* Reduce squared differences */
    {
        unsigned s;
        for (s = n / 2; s > 32; s >>= 1) {
            if (tid < s) {
                smem[tid] += smem[tid + s];
            }
            __syncthreads();
        }
    }

    if (tid < 32) {
        unsigned mask = 0xFFFFFFFFu;
        float sum_sq = smem[tid];

        sum_sq += __shfl_down_sync(mask, sum_sq, 16);
        sum_sq += __shfl_down_sync(mask, sum_sq, 8);
        sum_sq += __shfl_down_sync(mask, sum_sq, 4);
        sum_sq += __shfl_down_sync(mask, sum_sq, 2);
        sum_sq += __shfl_down_sync(mask, sum_sq, 1);

        if (tid == 0) {
            /* Population variance */
            *var = sum_sq / (float)n;
        }
    }

    __syncthreads();
}

/* ====================================================================
 * Warp-Level Bitonic Sort
 *
 * Bitonic sort: O(log² n) steps, each step is compare-exchange.
 * For 32 elements (one warp): 5 × 6 / 2 = 15 stages of swap.
 *
 * Implemented with __shfl_xor_sync for butterfly pattern exchanges
 * followed by __shfl_down_sync for merging bitonic sequences.
 * ==================================================================== */

/* Internal: compare-exchange using shuffle */
__device__ __forceinline__ float bitonic_swap_float(
    float val, int dir, int distance, unsigned mask)
{
    float other = __shfl_xor_sync(mask, val, distance);
    int   lane  = warp_lane_id();

    /* Direction: 0 = ascending, 1 = descending for this sub-sequence */
    int want_swap;

    if (dir == 0) {
        /* Ascending: lower lane gets min */
        want_swap = (lane < (lane ^ distance)) ? (val > other) : (val < other);
    } else {
        /* Descending: lower lane gets max */
        want_swap = (lane < (lane ^ distance)) ? (val < other) : (val > other);
    }

    return want_swap ? other : val;
}

__device__ __forceinline__ int bitonic_swap_int(
    int val, int dir, int distance, unsigned mask)
{
    int other = __shfl_xor_sync(mask, val, distance);
    int lane  = warp_lane_id();
    int want_swap;

    if (dir == 0) {
        want_swap = (lane < (lane ^ distance)) ? (val > other) : (val < other);
    } else {
        want_swap = (lane < (lane ^ distance)) ? (val < other) : (val > other);
    }

    return want_swap ? other : val;
}

/* Stage identifier for bitonic sort */
static __device__ __forceinline__ int bitonic_dir(
    int i, int j, int lane)
{
    /* Bit i of lane determines the direction for this sub-sequence */
    return (lane >> i) & 1;
}

__device__ __forceinline__ float warp_sort_ascending(float val)
{
    unsigned mask = 0xFFFFFFFFu;
    int lane = warp_lane_id();
    int i, j;

    /*
     * Bitonic sort for N=32:
     * For i = 2, 4, 8, 16, 32:
     *   For j = i/2, i/4, ..., 1:
     *     dir = (lane & i) ? descending : ascending
     *     swap with distance j
     */

    /* Stage sizes: 2, 4, 8, 16, 32 */
    int stages[] = {2, 4, 8, 16, 32};
    int s;

    for (s = 0; s < 5; s++) {
        int stage = stages[s];
        for (i = s; i >= 0; i--) {
            int distance = (1 << i);
            if (distance >= stage) continue;
            if (distance == 0) continue;

            int dir_val = (lane & stage) ? 1 : 0;
            val = bitonic_swap_float(val, dir_val, distance, mask);
        }
    }

    (void)i; (void)j;
    return val;
}

__device__ __forceinline__ int warp_sort_ascending_int(int val)
{
    unsigned mask = 0xFFFFFFFFu;
    int lane = warp_lane_id();
    int s;

    int stages[] = {2, 4, 8, 16, 32};

    for (s = 0; s < 5; s++) {
        int stage = stages[s];
        int i;
        for (i = s; i >= 0; i--) {
            int distance = (1 << i);
            if (distance >= stage) continue;
            if (distance == 0) continue;

            int dir_val = (lane & stage) ? 1 : 0;
            val = bitonic_swap_int(val, dir_val, distance, mask);
        }
    }

    return val;
}

__device__ __forceinline__ float warp_select_kth(float val, int k)
{
    unsigned mask = 0xFFFFFFFFu;
    int lane = warp_lane_id();

    if (k < 0) k = 0;
    if (k > 31) k = 31;

    val = warp_sort_ascending(val);

    /* After sort, lane 0 has min, lane 31 has max.
     * Broadcast k-th element from lane k. */
    return __shfl_sync(mask, val, k);
}
