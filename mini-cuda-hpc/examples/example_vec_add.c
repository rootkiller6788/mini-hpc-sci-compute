#include "cuda_kernel_exec.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/*
 * Vector Addition: C = A + B
 * Demonstrates: kernel launch, thread indexing, global index computation,
 *               1D grid/block configuration.
 */

__global__ void vec_add_kernel(
    const float *a,
    const float *b,
    float       *c,
    int          n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}

int main(void)
{
    int n = 1 << 24;  /* 16M elements */
    size_t bytes = n * sizeof(float);
    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;
    int block_size, grid_size;
    cudaError_t err;

    printf("=== Vector Addition Example ===\n");
    printf("Elements: %d\n", n);

    /* Allocate host memory */
    h_a = (float*)malloc(bytes);
    h_b = (float*)malloc(bytes);
    h_c = (float*)malloc(bytes);

    if (!h_a || !h_b || !h_c) {
        fprintf(stderr, "Host malloc failed\n");
        return 1;
    }

    /* Initialize input data */
    {
        int i;
        for (i = 0; i < n; i++) {
            h_a[i] = 1.0f;
            h_b[i] = (float)i;
        }
    }

    /* Allocate device memory */
    if (cudaMalloc(&d_a, bytes) != cudaSuccess ||
        cudaMalloc(&d_b, bytes) != cudaSuccess ||
        cudaMalloc(&d_c, bytes) != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed\n");
        free(h_a); free(h_b); free(h_c);
        return 1;
    }

    /* Copy input to device */
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    /* Compute launch configuration */
    err = compute_launch_config_1d(
        (const void*)vec_add_kernel,
        &block_size, &grid_size, n);

    if (err != cudaSuccess) {
        fprintf(stderr, "Launch config failed\n");
        goto cleanup;
    }

    printf("Launch config: block=%d, grid=%d\n", block_size, grid_size);

    /* Launch kernel */
    vec_add_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, n);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel launch failed: %s\n",
                cudaGetErrorString(err));
        goto cleanup;
    }

    /* Copy result back */
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    /* Verify */
    {
        int i, errors = 0;
        for (i = 0; i < n; i++) {
            float expected = h_a[i] + h_b[i];
            if (fabsf(h_c[i] - expected) > 1e-4f) {
                if (errors < 5)
                    printf("Mismatch[%d]: got %f, expected %f\n",
                           i, h_c[i], expected);
                errors++;
            }
        }
        if (errors == 0)
            printf("PASS: All %d elements correct\n", n);
        else
            printf("FAIL: %d errors\n", errors);
    }

    /* Occupancy info */
    occupancy_info((const void*)vec_add_kernel, block_size, 0, 0);

cleanup:
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);

    return 0;
}
