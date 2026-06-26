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

/* ------------------------------------------------------------------------
 * Stream Callback — 流回调 (L3: Engineering)
 * ------------------------------------------------------------------------
 * cudaStreamAddCallback: register a host function to be called after
 * all preceding operations in the stream complete.
 *
 * Restrictions on callback:
 *   - Cannot call CUDA API (except cudaEventRecord, cudaStreamQuery)
 *   - Must not block (can cause deadlock)
 *   - Only one callback can execute at a time per device
 */

/**
 * Callback type: function executing on host when stream reaches it.
 * @param stream  stream that reached the callback
 * @param status  cudaSuccess or error
 * @param user_data user-provided data pointer
 */
typedef void (*StreamCallback)(cudaStream_t stream, cudaError_t status, void *user_data);

/**
 * Add a host callback to a stream.
 * The callback fires after all preceding work in the stream completes.
 */
cudaError_t stream_add_callback(
    cudaStream_t   stream,
    StreamCallback callback,
    void          *user_data);

/* ------------------------------------------------------------------------
 * Stream Priority — 流优先级 (L8: Advanced)
 * ------------------------------------------------------------------------
 * Higher priority streams may execute ahead of lower priority streams.
 * Priority range: [greatest_priority, least_priority] where lower = higher prio.
 * Only applies to compute kernels, not memory copies.
 */

/**
 * Create a stream with a specific priority.
 * @param stream   [out]
 * @param priority integer priority (lower = higher priority)
 * @param flags    cudaStreamDefault or cudaStreamNonBlocking
 */
cudaError_t stream_create_with_priority(
    cudaStream_t *stream,
    int           priority,
    unsigned int  flags);

/**
 * Query the priority range for the current device.
 * @param least    [out] highest numerical value (lowest priority)
 * @param greatest [out] lowest numerical value (highest priority)
 */
cudaError_t stream_priority_range(int *least, int *greatest);

/* ------------------------------------------------------------------------
 * Batch Event Operations — 批量事件 (L8: Optimization)
 * ------------------------------------------------------------------------
 * Using multiple events for dependency chain management in complex
 * multi-stream pipelines.
 */

/**
 * Event dependency chain: a list of events that enforce ordering
 * across streams for N-way pipeline stages.
 */
typedef struct {
    cudaEvent_t *events;
    int          num_events;
    int          stages;  /* number of pipeline stages */
} EventChain;

/**
 * Create an event chain for pipeline dependency management.
 * @param stages  number of pipeline stages (e.g., H2D, kernel, D2H)
 */
cudaError_t event_chain_create(EventChain *chain, int stages);

/**
 * Record event `stage` from `stages` ago into the current stream.
 * Used to set up cross-stream dependencies.
 * @param chain      event chain
 * @param stream     current stream
 * @param stage_idx  which stage event to record
 */
cudaError_t event_chain_record(
    EventChain   *chain,
    cudaStream_t  stream,
    int           stage_idx);

/**
 * Make current stream wait for the event recorded `stages` ago.
 * @param chain      event chain
 * @param stream     stream that will wait
 * @param stage_idx  which past event to wait on
 */
cudaError_t event_chain_wait(
    EventChain   *chain,
    cudaStream_t  stream,
    int           stage_idx);

/**
 * Destroy the event chain.
 */
void event_chain_destroy(EventChain *chain);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_STREAM_EVENT_H */
