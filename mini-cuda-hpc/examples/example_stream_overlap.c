#include "cuda_stream_event.h"
#include "cuda_kernel_exec.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Stream Overlap Example: demonstrates copy+compute overlap.
 * Pipelining H2D → kernel → D2H across multiple streams.
 *
 * Kernel: simple vector scale (C = A * alpha + B)
 * Pipeline: split array into chunks, each stream handles one chunk.
 */

__global__ void vec_scale_add_kernel(
    const float * __restrict__ a,
    const float * __restrict__ b,
    float       * __restrict__ c,
    float         alpha,
    int           n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n) {
        c[tid] = a[tid] * alpha + b[tid];
    }
}

typedef struct {
    cudaStream_t stream;
    float       *d_a;
    float       *d_b;
    float       *d_c;
} StreamCtx;

int main(void)
{
    int n = 1 << 22;       /* 4M elements */
    int n_streams = 4;
    size_t bytes = n * sizeof(float);
    size_t chunk_bytes;
    int chunk_n, block_size, grid_size;
    int i;
    float *h_a_pinned, *h_b_pinned, *h_c_pinned;
    StreamCtx *ctx;
    cudaError_t err;
    cudaEvent_t start, end;
    float ms_overlap, ms_serial;

    printf("=== Stream Overlap Example ===\n");
    printf("Total elements: %d, streams: %d\n", n, n_streams);

    chunk_n    = (n + n_streams - 1) / n_streams;
    chunk_bytes = chunk_n * sizeof(float);

    err = cudaHostAlloc((void**)&h_a_pinned, bytes, cudaHostAllocDefault);
    err = cudaHostAlloc((void**)&h_b_pinned, bytes, cudaHostAllocDefault);
    err = cudaHostAlloc((void**)&h_c_pinned, bytes, cudaHostAllocDefault);

    if (err != cudaSuccess || !h_a_pinned || !h_b_pinned || !h_c_pinned) {
        fprintf(stderr, "Pinned memory allocation failed\n");
        return 1;
    }

    for (i = 0; i < n; i++) {
        h_a_pinned[i] = (float)(i % 100);
        h_b_pinned[i] = (float)((i * 3) % 100);
    }

    ctx = (StreamCtx*)calloc(n_streams, sizeof(StreamCtx));
    if (!ctx) {
        fprintf(stderr, "Context allocation failed\n");
        return 1;
    }

    for (i = 0; i < n_streams; i++) {
        cudaStreamCreateWithFlags(
            &ctx[i].stream, cudaStreamNonBlocking);

        cudaMalloc(&ctx[i].d_a, chunk_bytes);
        cudaMalloc(&ctx[i].d_b, chunk_bytes);
        cudaMalloc(&ctx[i].d_c, chunk_bytes);
    }

    err = compute_launch_config_1d(
        (const void*)vec_scale_add_kernel,
        &block_size, &grid_size, chunk_n);

    if (err != cudaSuccess) {
        fprintf(stderr, "Launch config failed\n");
        goto cleanup;
    }

    printf("Block size: %d, grid per chunk: %d\n", block_size, grid_size);

    /* ====================================================================
     * Overlapped execution
     * ==================================================================== */
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    cudaEventRecord(start, 0);

    for (i = 0; i < n_streams; i++) {
        int offset = i * chunk_n;
        int my_n;

        if (i == n_streams - 1)
            my_n = n - offset;
        else
            my_n = chunk_n;

        if (my_n <= 0) continue;

        cudaMemcpyAsync(
            ctx[i].d_a,
            h_a_pinned + offset,
            my_n * sizeof(float),
            cudaMemcpyHostToDevice,
            ctx[i].stream);

        cudaMemcpyAsync(
            ctx[i].d_b,
            h_b_pinned + offset,
            my_n * sizeof(float),
            cudaMemcpyHostToDevice,
            ctx[i].stream);

        vec_scale_add_kernel<<<grid_size, block_size, 0, ctx[i].stream>>>(
            ctx[i].d_a,
            ctx[i].d_b,
            ctx[i].d_c,
            2.0f,
            my_n);

        cudaMemcpyAsync(
            h_c_pinned + offset,
            ctx[i].d_c,
            my_n * sizeof(float),
            cudaMemcpyDeviceToHost,
            ctx[i].stream);
    }

    cudaDeviceSynchronize();

    cudaEventRecord(end, 0);
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&ms_overlap, start, end);

    printf("Overlapped time: %.3f ms\n", ms_overlap);

    /* Verify correctness */
    {
        int errors = 0;
        for (i = 0; i < n; i++) {
            float expected = h_a_pinned[i] * 2.0f + h_b_pinned[i];
            if (fabsf(h_c_pinned[i] - expected) > 1e-4f) {
                if (errors < 3)
                    printf("Error[%d]: got %f, want %f\n",
                           i, h_c_pinned[i], expected);
                errors++;
            }
        }
        if (errors == 0)
            printf("Verification PASS\n");
        else
            printf("Verification FAIL: %d errors\n", errors);
    }

    /* ====================================================================
     * Serial execution (for comparison)
     * ==================================================================== */
    {
        float *d_a, *d_b, *d_c;
        cudaEvent_t s_start, s_end;
        float ms_s;

        cudaMalloc(&d_a, bytes);
        cudaMalloc(&d_b, bytes);
        cudaMalloc(&d_c, bytes);

        cudaEventCreate(&s_start);
        cudaEventCreate(&s_end);

        cudaEventRecord(s_start, 0);

        cudaMemcpy(d_a, h_a_pinned, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_b_pinned, bytes, cudaMemcpyHostToDevice);

        {
            int serial_grid = (n + block_size - 1) / block_size;
            vec_scale_add_kernel<<<serial_grid, block_size>>>(
                d_a, d_b, d_c, 2.0f, n);
        }

        cudaMemcpy(h_c_pinned, d_c, bytes, cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();

        cudaEventRecord(s_end, 0);
        cudaEventSynchronize(s_end);
        cudaEventElapsedTime(&ms_s, s_start, s_end);

        printf("Serial time:     %.3f ms\n", ms_s);
        printf("Speedup (overlap/serial): %.2fx\n", ms_s / ms_overlap);

        cudaEventDestroy(s_start);
        cudaEventDestroy(s_end);

        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }

cleanup:
    cudaEventDestroy(start);
    cudaEventDestroy(end);

    for (i = 0; i < n_streams; i++) {
        if (ctx[i].d_a) cudaFree(ctx[i].d_a);
        if (ctx[i].d_b) cudaFree(ctx[i].d_b);
        if (ctx[i].d_c) cudaFree(ctx[i].d_c);
        cudaStreamDestroy(ctx[i].stream);
    }
    free(ctx);

    cudaFreeHost(h_a_pinned);
    cudaFreeHost(h_b_pinned);
    cudaFreeHost(h_c_pinned);

    return 0;
}
