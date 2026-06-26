#include "cuda_mem_model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

cudaError_t device_malloc_aligned(void **devptr, size_t bytes, size_t alignment)
{
    cudaError_t err;
    char *base;

    if (alignment == 0 || (alignment & (alignment - 1)) != 0)
        return cudaErrorInvalidValue;

    err = cudaMalloc((void**)&base, bytes + alignment);
    if (err != cudaSuccess) return err;

    {
        uintptr_t addr = (uintptr_t)base;
        uintptr_t aligned = (addr + alignment - 1) & ~(alignment - 1);
        *devptr = (void*)aligned;
    }

    return cudaSuccess;
}

cudaError_t device_memory_info(size_t *total, size_t *free)
{
    return cudaMemGetInfo(free, total);
}

cudaError_t shared_memory_config(int device, size_t *per_block_max, size_t *per_sm_max)
{
    int current_dev;
    cudaError_t err;

    err = cudaGetDevice(&current_dev);
    if (err != cudaSuccess) return err;

    err = cudaSetDevice(device);
    if (err != cudaSuccess) return err;

    cudaDeviceGetAttribute((int*)per_block_max,
        cudaDevAttrMaxSharedMemoryPerBlock, device);
    cudaDeviceGetAttribute((int*)per_sm_max,
        cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);

    err = cudaSetDevice(current_dev);
    return err;
}

cudaError_t shared_memory_cache_preference(cudaFuncCache config)
{
    return cudaDeviceSetCacheConfig(config);
}

cudaError_t unified_malloc_preferred(void **ptr, size_t bytes, int hint_device)
{
    cudaError_t err;
    int current_dev;

    err = cudaMallocManaged(ptr, bytes);
    if (err != cudaSuccess) return err;

    if (hint_device >= 0) {
        err = cudaGetDevice(&current_dev);
        if (err != cudaSuccess) return err;

        err = cudaMemAdvise(*ptr, bytes,
            cudaMemAdviseSetPreferredLocation, hint_device);
    }

    return err;
}

cudaError_t unified_prefetch(void *ptr, size_t bytes, int device)
{
    int current_dev;
    cudaError_t err;

    err = cudaGetDevice(&current_dev);
    if (err != cudaSuccess) return err;

    return cudaMemPrefetchAsync(ptr, bytes, device, 0);
}

cudaError_t pinned_malloc(void **ptr, size_t bytes, unsigned int flags)
{
    return cudaHostAlloc(ptr, bytes, flags);
}

cudaError_t zerocopy_alloc(void **host_ptr, void **device_ptr, size_t bytes)
{
    cudaError_t err;

    err = cudaHostAlloc(host_ptr, bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) return err;

    err = cudaHostGetDevicePointer(device_ptr, *host_ptr, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(*host_ptr);
        *host_ptr = NULL;
    }

    return err;
}

cudaError_t async_copy(
    void       *dst,
    const void *src,
    size_t      bytes,
    cudaMemcpyKind kind,
    cudaStream_t   stream)
{
    return cudaMemcpyAsync(dst, src, bytes, kind, stream);
}

float memcpy_bandwidth_estimate(size_t bytes, cudaMemcpyKind kind)
{
    cudaError_t err;
    cudaEvent_t start, end;
    void *d_buf = NULL, *h_buf = NULL;
    float ms = 0.0f, gbps = 0.0f;
    int iterations = 5;

    (void)kind;

    err = cudaEventCreate(&start);
    if (err != cudaSuccess) return 0.0f;
    err = cudaEventCreate(&end);
    if (err != cudaSuccess) { cudaEventDestroy(start); return 0.0f; }

    err = cudaMalloc(&d_buf, bytes);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMallocHost(&h_buf, bytes);
    if (err != cudaSuccess) goto cleanup;

    memset(h_buf, 0xAB, bytes);

    err = cudaEventRecord(start, 0);
    if (err != cudaSuccess) goto cleanup;

    {
        int i;
        for (i = 0; i < iterations; i++) {
            err = cudaMemcpy(d_buf, h_buf, bytes,
                cudaMemcpyHostToDevice);
            if (err != cudaSuccess) goto cleanup;

            err = cudaMemcpy(h_buf, d_buf, bytes,
                cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) goto cleanup;
        }
    }

    err = cudaEventRecord(end, 0);
    if (err != cudaSuccess) goto cleanup;

    err = cudaEventSynchronize(end);
    if (err != cudaSuccess) goto cleanup;

    err = cudaEventElapsedTime(&ms, start, end);
    if (err != cudaSuccess) goto cleanup;

    gbps = (float)(bytes * iterations * 2) / (ms / 1000.0f) / 1e9f;

cleanup:
    if (h_buf) cudaFreeHost(h_buf);
    if (d_buf) cudaFree(d_buf);
    cudaEventDestroy(start);
    cudaEventDestroy(end);

    return gbps;
}
