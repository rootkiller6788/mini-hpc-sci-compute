#include "cuda_stream_event.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

cudaError_t stream_create(cudaStream_t *stream, unsigned int flags)
{
    return cudaStreamCreateWithFlags(stream, flags);
}

cudaError_t stream_sync(cudaStream_t stream)
{
    return cudaStreamSynchronize(stream);
}

cudaError_t stream_query(cudaStream_t stream)
{
    return cudaStreamQuery(stream);
}

cudaError_t stream_wait_event(
    cudaStream_t dst_stream,
    cudaEvent_t  event,
    unsigned int flags)
{
    return cudaStreamWaitEvent(dst_stream, event, flags);
}

cudaError_t event_create_timing(cudaEvent_t *event)
{
    return cudaEventCreate(event);
}

cudaError_t event_record(cudaEvent_t event, cudaStream_t stream)
{
    return cudaEventRecord(event, stream);
}

cudaError_t event_elapsed_ms(float *ms, cudaEvent_t start, cudaEvent_t end)
{
    return cudaEventElapsedTime(ms, start, end);
}

cudaError_t event_bandwidth_gbps(
    size_t      bytes,
    cudaEvent_t start,
    cudaEvent_t end,
    float      *gbps)
{
    float ms;
    cudaError_t err;

    err = cudaEventElapsedTime(&ms, start, end);
    if (err != cudaSuccess) return err;

    if (ms > 0.0f)
        *gbps = (float)(bytes) / (ms / 1000.0f) / 1e9f;
    else
        *gbps = 0.0f;

    return cudaSuccess;
}

OverlapPipeline* overlap_pipeline_create(
    int     n_streams,
    int     total_count,
    size_t  elem_bytes)
{
    OverlapPipeline *pipes;
    int i, chunk_size;

    if (n_streams <= 0 || total_count <= 0 || elem_bytes == 0)
        return NULL;

    pipes = (OverlapPipeline*)calloc(n_streams, sizeof(OverlapPipeline));
    if (!pipes) return NULL;

    chunk_size = (total_count + n_streams - 1) / n_streams;

    for (i = 0; i < n_streams; i++) {
        cudaError_t err;
        int my_chunk = chunk_size;
        if (i == n_streams - 1)
            my_chunk = total_count - i * chunk_size;
        if (my_chunk <= 0) my_chunk = 0;

        pipes[i].chunk_size = my_chunk;

        err = cudaStreamCreateWithFlags(
            &pipes[i].stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            overlap_pipeline_destroy(pipes, i);
            return NULL;
        }

        if (my_chunk > 0) {
            size_t nbytes = my_chunk * elem_bytes;

            cudaMalloc((void**)&pipes[i].d_a, nbytes);
            cudaMalloc((void**)&pipes[i].d_b, nbytes);
            cudaMalloc((void**)&pipes[i].d_c, nbytes);
            cudaHostAlloc((void**)&pipes[i].h_a, nbytes,
                cudaHostAllocDefault);
            cudaHostAlloc((void**)&pipes[i].h_b, nbytes,
                cudaHostAllocDefault);
            cudaHostAlloc((void**)&pipes[i].h_c, nbytes,
                cudaHostAllocDefault);
        }
    }

    return pipes;
}

void overlap_pipeline_destroy(OverlapPipeline *p, int n_streams)
{
    int i;

    if (!p) return;

    for (i = 0; i < n_streams; i++) {
        if (p[i].h_a) cudaFreeHost(p[i].h_a);
        if (p[i].h_b) cudaFreeHost(p[i].h_b);
        if (p[i].h_c) cudaFreeHost(p[i].h_c);
        if (p[i].d_a) cudaFree(p[i].d_a);
        if (p[i].d_b) cudaFree(p[i].d_b);
        if (p[i].d_c) cudaFree(p[i].d_c);
        cudaStreamDestroy(p[i].stream);
    }

    free(p);
}

cudaError_t overlap_vec_add(
    OverlapPipeline *pipes,
    int              n_streams,
    int              chunk_size,
    int              total_count)
{
    /*
     * Pseudopipeline: for real overlap, the user writes a
     * vec-add kernel and passes it. Here we document the pattern:
     *
     * for (i = 0; i < n_streams; i++) {
     *     int s = i % n_streams;
     *     cudaMemcpyAsync(d_a, h_a, bytes, H2D, stream[s]);
     *     cudaMemcpyAsync(d_b, h_b, bytes, H2D, stream[s]);
     *     vec_add_kernel<<<grid, block, 0, stream[s]>>>(d_a, d_b, d_c, N);
     *     cudaMemcpyAsync(h_c, d_c, bytes, D2H, stream[s]);
     * }
     *
     * For full overlap with 3 stages (H2D, kernel, D2H) use at least
     * 2-3 streams to pipeline across chunks.
     */
    (void)pipes; (void)n_streams; (void)chunk_size; (void)total_count;

    return cudaSuccess;
}

cudaError_t stream_event_device_info(int device)
{
    int current, async_engines, overlap;
    cudaError_t err;

    err = cudaGetDevice(&current);
    if (err != cudaSuccess) return err;

    err = cudaSetDevice(device);
    if (err != cudaSuccess) return err;

    cudaDeviceGetAttribute(&async_engines,
        cudaDevAttrAsyncEngineCount, device);
    cudaDeviceGetAttribute(&overlap,
        cudaDevAttrDeviceOverlap, device);

    printf("[Stream/Event] Device %d\n", device);
    printf("  Async engine count      = %d\n", async_engines);
    printf("  Device overlap supported = %s\n",
           overlap ? "yes" : "no");

    err = cudaSetDevice(current);
    return err;
}

/* ====================================================================
 * Stream Callback
 * ==================================================================== */

cudaError_t stream_add_callback(
    cudaStream_t   stream,
    StreamCallback callback,
    void          *user_data)
{
    unsigned int flags = 0;

    if (!callback) return cudaErrorInvalidValue;

    return cudaStreamAddCallback(stream, callback, user_data, flags);
}

/* ====================================================================
 * Stream Priority
 * ==================================================================== */

cudaError_t stream_create_with_priority(
    cudaStream_t *stream,
    int           priority,
    unsigned int  flags)
{
    if (!stream) return cudaErrorInvalidValue;
    return cudaStreamCreateWithPriority(stream, flags, priority);
}

cudaError_t stream_priority_range(int *least, int *greatest)
{
    if (!least || !greatest) return cudaErrorInvalidValue;
    return cudaDeviceGetStreamPriorityRange(least, greatest);
}

/* ====================================================================
 * Batch Event Chain
 * ==================================================================== */

cudaError_t event_chain_create(EventChain *chain, int stages)
{
    int i;

    if (!chain || stages <= 0 || stages > 32)
        return cudaErrorInvalidValue;

    chain->events = (cudaEvent_t*)calloc(stages, sizeof(cudaEvent_t));
    if (!chain->events) return cudaErrorMemoryAllocation;

    chain->num_events = stages;
    chain->stages     = stages;

    for (i = 0; i < stages; i++) {
        cudaError_t err;
        err = cudaEventCreateWithFlags(&chain->events[i],
            cudaEventDisableTiming);
        if (err != cudaSuccess) {
            event_chain_destroy(chain);
            return err;
        }
    }

    return cudaSuccess;
}

cudaError_t event_chain_record(
    EventChain   *chain,
    cudaStream_t  stream,
    int           stage_idx)
{
    if (!chain || !chain->events) return cudaErrorInvalidValue;
    if (stage_idx < 0 || stage_idx >= chain->num_events)
        return cudaErrorInvalidValue;

    return cudaEventRecord(chain->events[stage_idx], stream);
}

cudaError_t event_chain_wait(
    EventChain   *chain,
    cudaStream_t  stream,
    int           stage_idx)
{
    if (!chain || !chain->events) return cudaErrorInvalidValue;
    if (stage_idx < 0 || stage_idx >= chain->num_events)
        return cudaErrorInvalidValue;

    return cudaStreamWaitEvent(stream, chain->events[stage_idx], 0);
}

void event_chain_destroy(EventChain *chain)
{
    int i;

    if (!chain || !chain->events) return;

    for (i = 0; i < chain->num_events; i++) {
        cudaEventDestroy(chain->events[i]);
    }

    free(chain->events);
    memset(chain, 0, sizeof(EventChain));
}
