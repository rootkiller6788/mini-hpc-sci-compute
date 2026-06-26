#include "cuda_mem_model.h"
#include "cuda_kernel_exec.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/*
 * Matrix Multiplication: C(m×n) = A(m×k) × B(k×n)
 * Demonstrates: shared memory tiling, coalesced global memory access,
 *                bank-conflict avoidance, blocking.
 */

#define TILE_SIZE 16
#define BLOCK_DIM TILE_SIZE

__global__ void matmul_tiled_kernel(
    const float * __restrict__ a,
    const float * __restrict__ b,
    float       * __restrict__ c,
    int           m,
    int           n,
    int           k)
{
    __shared__ float tile_a[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_b[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float acc = 0.0f;

    int t;
    for (t = 0; t < (k + TILE_SIZE - 1) / TILE_SIZE; t++) {
        int a_col = t * TILE_SIZE + threadIdx.x;
        int b_row = t * TILE_SIZE + threadIdx.y;

        if (row < m && a_col < k)
            tile_a[threadIdx.y][threadIdx.x] = a[row * k + a_col];
        else
            tile_a[threadIdx.y][threadIdx.x] = 0.0f;

        if (b_row < k && col < n)
            tile_b[threadIdx.y][threadIdx.x] = b[b_row * n + col];
        else
            tile_b[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        {
            int i;
            for (i = 0; i < TILE_SIZE; i += 4) {
                acc += tile_a[threadIdx.y][i]     * tile_b[i][threadIdx.x];
                acc += tile_a[threadIdx.y][i + 1] * tile_b[i + 1][threadIdx.x];
                acc += tile_a[threadIdx.y][i + 2] * tile_b[i + 2][threadIdx.x];
                acc += tile_a[threadIdx.y][i + 3] * tile_b[i + 3][threadIdx.x];
            }
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}

static void init_random(float *data, int count)
{
    int i;
    for (i = 0; i < count; i++) {
        data[i] = (float)(rand() % 1000) / 100.0f;
    }
}

static float verify_matmul(
    const float *h_a,
    const float *h_b,
    const float *h_c,
    int m, int n, int k)
{
    float max_err = 0.0f;
    int i, j, l;

    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            float expected = 0.0f;

            for (l = 0; l < k; l++) {
                expected += h_a[i * k + l] * h_b[l * n + j];
            }

            float err = fabsf(h_c[i * n + j] - expected);
            if (err > max_err) max_err = err;
        }
    }

    return max_err;
}

int main(void)
{
    int m = 512, k = 512, n = 512;
    size_t bytes_a = m * k * sizeof(float);
    size_t bytes_b = k * n * sizeof(float);
    size_t bytes_c = m * n * sizeof(float);

    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;
    dim3 block, grid;
    cudaEvent_t start, end;
    float ms, gflops;

    printf("=== Matrix Multiplication Example ===\n");
    printf("Dimensions: A(%dx%d) x B(%dx%d) = C(%dx%d)\n", m, k, k, n, m, n);
    printf("Tile size: %d\n", TILE_SIZE);

    h_a = (float*)malloc(bytes_a);
    h_b = (float*)malloc(bytes_b);
    h_c = (float*)malloc(bytes_c);

    if (!h_a || !h_b || !h_c) {
        fprintf(stderr, "Host malloc failed\n");
        return 1;
    }

    srand(42);
    init_random(h_a, m * k);
    init_random(h_b, k * n);

    cudaMalloc(&d_a, bytes_a);
    cudaMalloc(&d_b, bytes_b);
    cudaMalloc(&d_c, bytes_c);

    cudaMemcpy(d_a, h_a, bytes_a, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes_b, cudaMemcpyHostToDevice);

    block = dim3(TILE_SIZE, TILE_SIZE, 1);
    grid  = dim3(
        (n + TILE_SIZE - 1) / TILE_SIZE,
        (m + TILE_SIZE - 1) / TILE_SIZE,
        1);

    printf("Grid: %dx%d, Block: %dx%d, Threads/block: %d\n",
           grid.x, grid.y, block.x, block.y,
           block.x * block.y);

    cudaEventCreate(&start);
    cudaEventCreate(&end);

    cudaEventRecord(start, 0);
    matmul_tiled_kernel<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    cudaEventRecord(end, 0);
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&ms, start, end);

    {
        long long flops = 2LL * m * n * k;
        gflops = (float)flops / (ms / 1000.0f) / 1e9f;
        printf("Kernel time: %.3f ms\n", ms);
        printf("Performance: %.2f GFLOPS\n", gflops);
    }

    cudaMemcpy(h_c, d_c, bytes_c, cudaMemcpyDeviceToHost);

    {
        float max_err = verify_matmul(h_a, h_b, h_c, m, n, k);
        printf("Max error: %e\n", max_err);
        printf("%s\n", max_err < 1e-3f ? "PASS" : "FAIL");
    }

    cudaEventDestroy(start);
    cudaEventDestroy(end);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    free(h_a);
    free(h_b);
    free(h_c);

    return 0;
}
