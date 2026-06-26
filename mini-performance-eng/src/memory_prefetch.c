#include "memory_prefetch.h"
#include <stdlib.h>
#include <string.h>

size_t prefetch_distance(double mem_latency_ns, double bytes_per_cycle,
                         size_t line_size)
{
    if (bytes_per_cycle <= 0.0) return 1;
    if (line_size == 0) line_size = 64;
    double bytes_per_ns = bytes_per_cycle;
    double bytes_in_flight = mem_latency_ns * bytes_per_ns;
    size_t lines = (size_t)(bytes_in_flight / (double)line_size);
    return lines > 0 ? lines : 1;
}

void prefetch_stream_read(const double *src, double *dst, size_t n,
                          size_t prefetch_dist)
{
    if (prefetch_dist == 0) prefetch_dist = 8;
    size_t i;
    for (i = 0; i + prefetch_dist < n; i++) {
        PREFETCHT0(src + i + prefetch_dist);
        dst[i] = src[i];
    }
    for (; i < n; i++)
        dst[i] = src[i];
}

void prefetch_stream_write(double *dst, const double *src, size_t n,
                           size_t prefetch_dist)
{
    if (prefetch_dist == 0) prefetch_dist = 8;
    size_t i;
    for (i = 0; i + prefetch_dist < n; i++) {
        PREFETCHT0(dst + i + prefetch_dist);
        dst[i] = src[i];
    }
    for (; i < n; i++)
        dst[i] = src[i];
}

void prefetch_stream_nta(const double *src, double *dst, size_t n,
                          size_t prefetch_dist)
{
    if (prefetch_dist == 0) prefetch_dist = 8;
    size_t i;
    for (i = 0; i + prefetch_dist < n; i++) {
        PREFETCHNTA(src + i + prefetch_dist);
        dst[i] = src[i];
    }
    for (; i < n; i++)
        dst[i] = src[i];
}

void prefetch_gather(const double *restrict index,
                     const double *restrict src,
                     double *restrict dst, size_t n,
                     size_t prefetch_ahead)
{
    if (prefetch_ahead == 0) prefetch_ahead = 4;
    size_t i;
    for (i = 0; i + prefetch_ahead < n; i++) {
        size_t future_idx = (size_t)index[i + prefetch_ahead];
        PREFETCHT0(src + future_idx);
        dst[i] = src[(size_t)index[i]];
    }
    for (; i < n; i++)
        dst[i] = src[(size_t)index[i]];
}

void prefetch_2d_forward(const double *matrix, size_t rows, size_t cols,
                          size_t prefetch_dist)
{
    double sum = 0.0;
    for (size_t r = 0; r < rows; r++) {
        const double *row = matrix + r * cols;
        for (size_t c = 0; c + prefetch_dist < cols; c++) {
            PREFETCHT0(row + c + prefetch_dist);
            sum += row[c];
        }
        for (size_t c = cols - prefetch_dist; c < cols; c++)
            sum += row[c];
    }
    (void)sum;
}

void prefetch_2d_backward(const double *matrix, size_t rows, size_t cols,
                           size_t prefetch_dist)
{
    double sum = 0.0;
    for (size_t r = 0; r < rows; r++) {
        const double *row = matrix + r * cols;
        for (size_t c = cols; c > prefetch_dist; c--) {
            PREFETCHT0(row + c - prefetch_dist - 1);
            sum += row[c - 1];
        }
        for (size_t c = prefetch_dist; c > 0; c--)
            sum += row[c - 1];
    }
    (void)sum;
}

void prefetch_loop_tiled(const double *a, const double *b, double *c,
                          int n, int tile_size, int prefetch_dist)
{
    memset(c, 0, (size_t)n * (size_t)n * sizeof(double));
    if (prefetch_dist <= 0) prefetch_dist = 2;
    for (int i0 = 0; i0 < n; i0 += tile_size) {
        int imax = (i0 + tile_size < n) ? i0 + tile_size : n;
        for (int j0 = 0; j0 < n; j0 += tile_size) {
            int jmax = (j0 + tile_size < n) ? j0 + tile_size : n;
            for (int k0 = 0; k0 < n; k0 += tile_size) {
                int kmax = (k0 + tile_size < n) ? k0 + tile_size : n;
                int next_k0 = k0 + tile_size;
                if (next_k0 < n) {
                    for (int p = 0; p < tile_size && (next_k0 + p) < n; p++) {
                        PREFETCHT0(a + i0 * n + next_k0 + p);
                        PREFETCHT0(b + (next_k0 + p) * n + j0);
                    }
                }
                for (int i = i0; i < imax; i++) {
                    for (int kk = k0; kk < kmax; kk++) {
                        double aik = a[i * n + kk];
                        for (int j = j0; j < jmax; j++) {
                            c[i * n + j] += aik * b[kk * n + j];
                        }
                    }
                }
            }
        }
    }
}

void prefetch_train_stride(const double *base, size_t stride,
                            size_t iterations)
{
    double sum = 0.0;
    for (size_t iter = 0; iter < iterations; iter++)
        for (size_t i = 0; i < stride; i++)
            sum += base[i];
    (void)sum;
}

void prefetch_strided_inject(const double *base, size_t stride,
                              size_t prefetch_dist, size_t n)
{
    const char *ptr = (const char *)base;
    size_t line_size = 64;
    for (size_t i = 0; i + prefetch_dist < n; i += stride) {
        PREFETCHT0(ptr + (i + prefetch_dist * stride) * line_size);
        volatile double x = base[i];
        (void)x;
    }
}

prefetch_params_t prefetch_calibrate(double cpu_freq_ghz,
                                      double mem_latency_ns,
                                      size_t cache_line_size)
{
    prefetch_params_t params;
    prefetch_params_init(&params, cpu_freq_ghz, mem_latency_ns, cache_line_size);
    return params;
}

void prefetch_params_init(prefetch_params_t *params,
                           double cpu_freq_ghz,
                           double mem_latency_ns,
                           size_t cache_line_size)
{
    params->mem_latency_ns = mem_latency_ns;
    params->bytes_per_cycle = cpu_freq_ghz * 32.0;
    params->cache_line_size = cache_line_size > 0 ? cache_line_size : 64;
    params->prefetch_distance_lines = prefetch_distance(
        mem_latency_ns, params->bytes_per_cycle, params->cache_line_size);
}

double prefetch_benchmark_read(const double *src, size_t n,
                                int use_prefetch, size_t dist)
{
    double sum = 0.0;
    if (use_prefetch && dist > 0) {
        size_t i;
        for (i = 0; i + dist < n; i++) {
            PREFETCHT0(src + i + dist);
            sum += src[i];
        }
        for (; i < n; i++)
            sum += src[i];
    } else {
        for (size_t i = 0; i < n; i++)
            sum += src[i];
    }
    return sum;
}

void prefetch_batch_process(const double **srcs, double *dst,
                             size_t n, size_t num_streams,
                             size_t prefetch_dist)
{
    if (prefetch_dist == 0) prefetch_dist = 4;
    for (size_t i = 0; i < n; i++) {
        if (i + prefetch_dist < n)
            for (size_t s = 0; s < num_streams; s++)
                PREFETCHT0(srcs[s] + i + prefetch_dist);
        double acc = 0.0;
        for (size_t s = 0; s < num_streams; s++)
            acc += srcs[s][i];
        dst[i] = acc;
    }
}

void prefetch_indirect_chain_demo(const double *table,
                                   const int *chain, size_t len)
{
    int idx = chain[0];
    for (size_t i = 0; i + 4 < len; i++) {
        PREFETCHT0(table + chain[i + 4]);
        idx = chain[(size_t)table[idx]];
    }
    (void)idx;
}

void prefetch_manual_stream(const double *src, double *dst,
                             size_t n, size_t dist_bytes)
{
    size_t cache_line = 64;
    size_t dist_lines = (dist_bytes + cache_line - 1) / cache_line;
    if (dist_lines == 0) dist_lines = 8;
    size_t dist_elems = dist_lines * (cache_line / sizeof(double));

    size_t i;
    for (i = 0; i + dist_elems < n; i++) {
        PREFETCHT0(src + i + dist_elems);
        dst[i] = src[i];
    }
    for (; i < n; i++)
        dst[i] = src[i];
}

void prefetch_software_pipe(const double *src, double *dst,
                             size_t n, int pipe_depth)
{
    if (pipe_depth <= 0) pipe_depth = 2;
    size_t pd = (size_t)pipe_depth;
    size_t i;
    size_t ahead = pd * 8;

    for (i = 0; i < pd && i < n; i++) {
        PREFETCHT0(src + i);
    }
    for (i = 0; i + ahead < n; i++) {
        PREFETCHT0(src + i + ahead);
        dst[i] = src[i];
    }
    for (; i < n; i++)
        dst[i] = src[i];
}
