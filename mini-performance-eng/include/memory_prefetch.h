#ifndef MEMORY_PREFETCH_H
#define MEMORY_PREFETCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef _MSC_VER
#define PREFETCHT0(addr)  _mm_prefetch((const char *)(addr), _MM_HINT_T0)
#define PREFETCHT1(addr)  _mm_prefetch((const char *)(addr), _MM_HINT_T1)
#define PREFETCHT2(addr)  _mm_prefetch((const char *)(addr), _MM_HINT_T2)
#define PREFETCHNTA(addr) _mm_prefetch((const char *)(addr), _MM_HINT_NTA)
#else
#define PREFETCHT0(addr)  __builtin_prefetch((addr), 0, 3)
#define PREFETCHT1(addr)  __builtin_prefetch((addr), 0, 2)
#define PREFETCHT2(addr)  __builtin_prefetch((addr), 0, 1)
#define PREFETCHNTA(addr) __builtin_prefetch((addr), 0, 0)
#endif

size_t prefetch_distance(double mem_latency_ns, double bytes_per_cycle,
                         size_t line_size);

void prefetch_stream_read(const double *src, double *dst, size_t n,
                          size_t prefetch_dist);

void prefetch_stream_write(double *dst, const double *src, size_t n,
                           size_t prefetch_dist);

void prefetch_stream_nta(const double *src, double *dst, size_t n,
                          size_t prefetch_dist);

void prefetch_gather(const double *restrict index,
                     const double *restrict src,
                     double *restrict dst, size_t n,
                     size_t prefetch_ahead);

void prefetch_2d_forward(const double *matrix, size_t rows, size_t cols,
                          size_t prefetch_dist);

void prefetch_2d_backward(const double *matrix, size_t rows, size_t cols,
                           size_t prefetch_dist);

void prefetch_loop_tiled(const double *a, const double *b, double *c,
                          int n, int tile_size, int prefetch_dist);

void prefetch_train_stride(const double *base, size_t stride,
                            size_t iterations);

typedef void (*prefetch_strided_fn)(const double *base, size_t stride,
                                    size_t prefetch_dist, size_t n);

void prefetch_strided_inject(const double *base, size_t stride,
                              size_t prefetch_dist, size_t n);

typedef struct {
    double mem_latency_ns;
    double bytes_per_cycle;
    size_t cache_line_size;
    size_t prefetch_distance_lines;
} prefetch_params_t;

prefetch_params_t prefetch_calibrate(double cpu_freq_ghz,
                                      double mem_latency_ns,
                                      size_t cache_line_size);

void prefetch_params_init(prefetch_params_t *params,
                           double cpu_freq_ghz,
                           double mem_latency_ns,
                           size_t cache_line_size);

double prefetch_benchmark_read(const double *src, size_t n,
                                int use_prefetch, size_t dist);

void prefetch_batch_process(const double **srcs, double *dst,
                             size_t n, size_t num_streams,
                             size_t prefetch_dist);

void prefetch_indirect_chain_demo(const double *table,
                                   const int *chain, size_t len);

void prefetch_manual_stream(const double *src, double *dst,
                             size_t n, size_t dist_bytes);

void prefetch_software_pipe(const double *src, double *dst,
                             size_t n, int pipe_depth);

#endif
