#ifndef CUDA_STREAM_EVENT_H
#define CUDA_STREAM_EVENT_H

#ifdef __cplusplus
extern "C" {
#endif

#include <cuda_runtime.h>

/* ========================================================================
 * CUDA Streams & Events — 流与事件
 * ========================================================================
 *
 * Stream (cudaStream_t):
 *   Sequence of GPU operations (kernel, memcpy, memset) executed in order.
 *   Operations in different streams may execute concurrently.
 *
 * Default stream (stream = 0):
 *   Synchronizes with all other streams (implicit barrier).
 *
 * Per-thread default stream: --default-stream per-thread compile flag
 *   Each host thread gets its own default stream, no global sync.
 *
 * Event (cudaEvent_t):
 *   Timestamp / sync point on a stream. Used for timing and dependencies.
 */

/* ------------------------------------------------------------------------
 * Stream Management — 流管理
 * ------------------------------------------------------------------------
 * cudaStreamCreate(&s)              — create non-blocking stream
 * cudaStreamCreateWithFlags(&s, flags)  — cudaStreamNonBlocking
 * cudaStreamDestroy(s)              — destroy stream
 * cudaStreamSynchronize(s)          — block host until stream completes
 * cudaStreamWaitEvent(s, e, flags)  — stream waits for event
 * cudaDeviceSynchronize()           — block host until all streams done
 * cudaStreamQuery(s)                — cudaSuccess if done, cudaErrorNotReady
 */

/**
 * Create a stream with specified flags.
 * @param flags  cudaStreamDefault / cudaStreamNonBlocking
 */
cudaError_t stream_create(cudaStream_t *stream, unsigned int flags);

/**
 * Wait for all operations on a stream to complete (blocking).
 */
cudaError_t stream_sync(cudaStream_t stream);

/**
 * Check if a stream has completed (non-blocking).
 * @return cudaSuccess if done, cudaErrorNotReady if still executing
 */
cudaError_t stream_query(cudaStream_t stream);

/**
 * Make dst_stream wait for an event recorded on src_stream.
 */
cudaError_t stream_wait_event(
    cudaStream_t dst_stream,
    cudaEvent_t  event,
    unsigned int flags);

/* ------------------------------------------------------------------------
 * Event Management & Timing — 事件管理与时序
 * ------------------------------------------------------------------------
 * cudaEventCreate(&e), cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming)
 * cudaEventRecord(e, stream)     — record event into stream
 * cudaEventSynchronize(e)        — block host until event recorded
 * cudaEventElapsedTime(&ms, start, end)  — time between two events (ms)
 * cudaEventDestroy(e)
 */

/**
 * Create an event for timing (enables timing, blocks host on sync).
 */
cudaError_t event_create_timing(cudaEvent_t *event);

/**
 * Record an event into a stream.
 */
cudaError_t event_record(cudaEvent_t event, cudaStream_t stream);

/**
 * Compute elapsed time in milliseconds between two recorded events.
 */
cudaError_t event_elapsed_ms(float *ms, cudaEvent_t start, cudaEvent_t end);

/**
 * Compute bandwidth in GB/s using elapsed time between two events
 * (typically record before/after a memcpy).
 * @param bytes  number of bytes transferred
 * @param start  event recorded before transfer
 * @param end    event recorded after transfer
 * @param gbps   [out] bandwidth in GB/s
 */
cudaError_t event_bandwidth_gbps(
    size_t      bytes,
    cudaEvent_t start,
    cudaEvent_t end,
    float      *gbps);

/* ------------------------------------------------------------------------
 * Overlapping Copy + Compute — 拷贝与计算重叠
 * ------------------------------------------------------------------------
 * Requires:
 *   1. Non-blocking stream (cudaStreamNonBlocking)
 *   2. Pinned (page-locked) host memory
 *   3. Async memcpy (cudaMemcpyAsync)
 *   4. Device with copy engine(s) independent of compute
 *
 * Pattern: split data into chunks, pipeline across 2+ streams:
 *   for i in 0..n_chunks:
 *       stream[i%2]: H2D copy chunk i
 *       stream[(i-1)%2]: kernel on chunk i-1
 *       stream[(i-2)%2]: D2H copy chunk i-2
 */

typedef struct {
    cudaStream_t  stream;
    float        *d_a;
    float        *d_b;
    float        *d_c;
    float        *h_a;          /* pinned host buffer */
    float        *h_b;
    float        *h_c;
    int           chunk_size;
} OverlapPipeline;

/**
 * Initialize an overlap pipeline for N-way concurrency.
 * @param n_streams     number of concurrent streams
 * @param total_count   total number of elements per array
 * @param elem_bytes    size of each element in bytes
 * @return array of pipelines (caller frees with overlap_pipeline_destroy)
 */
OverlapPipeline* overlap_pipeline_create(
    int     n_streams,
    int     total_count,
    size_t  elem_bytes);

/**
 * Destroy pipelines and free all resources.
 */
void overlap_pipeline_destroy(OverlapPipeline *p, int n_streams);

/**
 * Run a vector add with copy/compute overlap using the pipeline.
 */
cudaError_t overlap_vec_add(
    OverlapPipeline *pipes,
    int              n_streams,
    int              chunk_size,
    int              total_count);

/**
 * Print stream/event diagnostic info for the device.
 */
cudaError_t stream_event_device_info(int device);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_STREAM_EVENT_H */
