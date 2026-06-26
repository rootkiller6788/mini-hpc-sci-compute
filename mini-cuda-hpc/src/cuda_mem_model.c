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

/* ====================================================================
 * 2D / 3D Memory Copy
 * ==================================================================== */

cudaError_t memcpy2d_pitched(
    void          *dst,
    size_t         dpitch,
    const void    *src,
    size_t         spitch,
    size_t         width,
    size_t         height,
    cudaMemcpyKind kind)
{
    if (!dst || !src) return cudaErrorInvalidValue;
    if (width > dpitch || width > spitch) return cudaErrorInvalidValue;

    return cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}

cudaError_t malloc2d_pitched(
    void   **ptr,
    size_t  *pitch,
    size_t   width,
    size_t   height)
{
    if (!ptr || !pitch) return cudaErrorInvalidValue;
    if (width == 0 || height == 0) return cudaErrorInvalidValue;

    return cudaMallocPitch(ptr, pitch, width, height);
}

cudaError_t memcpy3d_volume(const Copy3DParams *params)
{
    cudaMemcpy3DParms p;

    if (!params) return cudaErrorInvalidValue;

    memset(&p, 0, sizeof(p));

    p.srcPtr.ptr      = (void*)params->src_ptr;
    p.srcPtr.pitch     = params->spitch;
    p.srcPtr.xsize     = params->width;
    p.srcPtr.ysize     = params->height;

    p.dstPtr.ptr      = params->dst_ptr;
    p.dstPtr.pitch     = params->dpitch;
    p.dstPtr.xsize     = params->width;
    p.dstPtr.ysize     = params->height;

    p.extent.width     = params->width;
    p.extent.height    = params->height;
    p.extent.depth     = params->depth;
    p.kind             = params->kind;

    (void)params->dspitch;
    (void)params->sspitch;

    return cudaMemcpy3D(&p);
}

/* ====================================================================
 * Texture Memory
 * ==================================================================== */

cudaError_t texture1d_create_linear(
    cudaTextureObject_t *tex,
    float                *dev_ptr,
    int                   count)
{
    cudaResourceDesc res_desc;
    cudaTextureDesc  tex_desc;
    cudaError_t      err;

    if (!tex || !dev_ptr || count <= 0)
        return cudaErrorInvalidValue;

    memset(&res_desc, 0, sizeof(res_desc));
    res_desc.resType = cudaResourceTypeLinear;
    res_desc.res.linear.devPtr   = dev_ptr;
    res_desc.res.linear.desc.f   = cudaChannelFormatKindFloat;
    res_desc.res.linear.desc.x   = 32;  /* 32 bits per channel */
    res_desc.res.linear.sizeInBytes = count * sizeof(float);

    memset(&tex_desc, 0, sizeof(tex_desc));
    tex_desc.addressMode[0] = cudaAddressModeClamp;
    tex_desc.filterMode      = cudaFilterModeLinear;
    tex_desc.readMode        = cudaReadModeElementType;
    tex_desc.normalizedCoords = 0;

    err = cudaCreateTextureObject(tex, &res_desc, &tex_desc, NULL);
    return err;
}

cudaError_t texture2d_create_normalized(
    cudaTextureObject_t *tex,
    float                *dev_ptr,
    int                   width,
    int                   height,
    size_t                pitch)
{
    cudaResourceDesc res_desc;
    cudaTextureDesc  tex_desc;

    if (!tex || !dev_ptr || width <= 0 || height <= 0)
        return cudaErrorInvalidValue;

    memset(&res_desc, 0, sizeof(res_desc));
    res_desc.resType = cudaResourceTypePitch2D;
    res_desc.res.pitch2D.devPtr = dev_ptr;
    res_desc.res.pitch2D.desc.f = cudaChannelFormatKindFloat;
    res_desc.res.pitch2D.desc.x = 32;
    res_desc.res.pitch2D.width  = width;
    res_desc.res.pitch2D.height = height;
    res_desc.res.pitch2D.pitchInBytes = pitch;

    memset(&tex_desc, 0, sizeof(tex_desc));
    tex_desc.addressMode[0] = cudaAddressModeClamp;
    tex_desc.addressMode[1] = cudaAddressModeClamp;
    tex_desc.filterMode      = cudaFilterModeLinear;
    tex_desc.readMode        = cudaReadModeElementType;
    tex_desc.normalizedCoords = 1;

    return cudaCreateTextureObject(tex, &res_desc, &tex_desc, NULL);
}

__device__ __forceinline__ float tex1d_fetch(
    cudaTextureObject_t tex, float x)
{
    return tex1Dfetch<float>(tex, (int)(x));
}

__device__ __forceinline__ float tex2d_fetch(
    cudaTextureObject_t tex, float x, float y)
{
    return tex2D<float>(tex, x, y);
}

cudaError_t texture_destroy(cudaTextureObject_t tex)
{
    if (tex == 0) return cudaErrorInvalidValue;
    return cudaDestroyTextureObject(tex);
}

/* ====================================================================
 * Memory Pool / Sub-Allocator
 * ==================================================================== */

cudaError_t mempool_create(GPUMemPool *pool, size_t pool_bytes)
{
    cudaError_t err;

    if (!pool) return cudaErrorInvalidValue;

    memset(pool, 0, sizeof(GPUMemPool));

    if (pool_bytes == 0) {
        size_t total, free;
        err = cudaMemGetInfo(&free, &total);
        if (err != cudaSuccess) return err;
        pool_bytes = free * 3 / 4;  /* 75% of free memory */
        if (pool_bytes == 0) pool_bytes = 1024 * 1024;
    }

    err = cudaMalloc(&pool->base, pool_bytes);
    if (err != cudaSuccess) return err;

    pool->total_bytes = pool_bytes;
    pool->used_bytes  = 0;
    pool->peak_bytes  = 0;
    pool->num_allocations = 0;

    return cudaSuccess;
}

cudaError_t mempool_alloc(GPUMemPool *pool, size_t bytes, void **ptr)
{
    size_t aligned;

    if (!pool || !ptr || bytes == 0) return cudaErrorInvalidValue;

    /* 256-byte alignment (CUDA requirement for coalesced access) */
    aligned = (bytes + 255) & ~((size_t)255);

    if (pool->used_bytes + aligned > pool->total_bytes)
        return cudaErrorMemoryAllocation;

    *ptr = (char*)pool->base + pool->used_bytes;
    pool->used_bytes += aligned;
    pool->num_allocations++;

    if (pool->used_bytes > pool->peak_bytes)
        pool->peak_bytes = pool->used_bytes;

    return cudaSuccess;
}

cudaError_t mempool_reset(GPUMemPool *pool)
{
    if (!pool) return cudaErrorInvalidValue;

    pool->used_bytes = 0;
    pool->num_allocations = 0;

    /* Optionally zero the pool */
    /* cudaMemset(pool->base, 0, pool->total_bytes); */

    return cudaSuccess;
}

cudaError_t mempool_destroy(GPUMemPool *pool)
{
    cudaError_t err;

    if (!pool) return cudaErrorInvalidValue;

    err = cudaFree(pool->base);
    memset(pool, 0, sizeof(GPUMemPool));

    return err;
}

void mempool_stats(const GPUMemPool *pool)
{
    if (!pool) return;

    printf("[MemPool] total=%zu KB, used=%zu KB (%.1f%%), "
           "peak=%zu KB, allocations=%d\n",
           pool->total_bytes / 1024,
           pool->used_bytes / 1024,
           pool->total_bytes > 0 ?
               100.0 * (double)pool->used_bytes / (double)pool->total_bytes
               : 0.0,
           pool->peak_bytes / 1024,
           pool->num_allocations);
}

/* ====================================================================
 * Memory Advice
 * ==================================================================== */

cudaError_t memadvice_set(
    void   *ptr,
    size_t  bytes,
    int     advice,
    int     device)
{
    cudaError_t err;
    cudaMemAdvise advise_val;

    if (!ptr || bytes == 0) return cudaErrorInvalidValue;

    switch (advice) {
        case 0:  /* ReadMostly */
            advise_val = cudaMemAdviseSetReadMostly;
            break;
        case 1:  /* PreferredLocation */
            advise_val = cudaMemAdviseSetPreferredLocation;
            break;
        case 2:  /* AccessedBy */
            advise_val = cudaMemAdviseSetAccessedBy;
            break;
        default:
            return cudaErrorInvalidValue;
    }

    err = cudaMemAdvise(ptr, bytes, advise_val, device);
    return err;
}
