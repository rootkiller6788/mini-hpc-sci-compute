#ifndef CACHE_BLOCKING_H
#define CACHE_BLOCKING_H

#include <stddef.h>
#include <stdint.h>

#define CACHE_L1_SIZE_DEFAULT   (32 * 1024)
#define CACHE_L2_SIZE_DEFAULT   (256 * 1024)
#define CACHE_L3_SIZE_DEFAULT   (8 * 1024 * 1024)
#define CACHE_LINE_SIZE         64

#define CACHE_BLOCK_ALIGN 64

typedef enum {
    LOOP_ORDER_IJK,
    LOOP_ORDER_IKJ,
    LOOP_ORDER_JIK,
    LOOP_ORDER_JKI,
    LOOP_ORDER_KIJ,
    LOOP_ORDER_KJI
} loop_order_t;

typedef enum {
    NUMA_POLICY_DEFAULT,
    NUMA_POLICY_FIRST_TOUCH,
    NUMA_POLICY_INTERLEAVE,
    NUMA_POLICY_BIND
} numa_policy_t;

typedef struct {
    size_t l1_size;
    size_t l2_size;
    size_t l3_size;
    size_t cache_line;
    int num_levels;
} cache_hierarchy_t;

double blocking_tile_size(size_t cache_size, size_t elem_size,
                          int num_arrays, double fill_fraction);

void cache_hierarchy_detect(cache_hierarchy_t *h);

void gemm_blocked_ijk(const double *a, const double *b, double *c,
                      int m, int n, int k, int block_size);

void gemm_blocked_ikj(const double *a, const double *b, double *c,
                      int m, int n, int k, int block_size);

void gemm_blocked_jik(const double *a, const double *b, double *c,
                      int m, int n, int k, int block_size);

void gemm_blocked_auto(const double *a, const double *b, double *c,
                       int m, int n, int k,
                       const cache_hierarchy_t *cache);

void gemm_loop_order(const double *a, const double *b, double *c,
                     int m, int n, int k, loop_order_t order);

void gemm_recursive_blocked(const double *a, const double *b, double *c,
                            int m, int n, int k,
                            int ar, int ac, int br, int bc, int cr, int cc,
                            int min_size);

void conv2d_blocked(const double *input, const double *filter, double *output,
                    int h, int w, int ci, int co,
                    int kh, int kw, int block_h, int block_w);

size_t morton_encode_2d(size_t x, size_t y);

void reorder_morton_2d(const double *src, double *dst,
                       size_t rows, size_t cols);

void prefetch_range(const void *addr, size_t bytes, int temporal);

#ifdef _MSC_VER
#define PREFETCH_R(addr)  do { _mm_prefetch((const char *)(addr), _MM_HINT_T0); } while (0)
#define PREFETCH_W(addr)  do { _mm_prefetch((const char *)(addr), _MM_HINT_ET0); } while (0)
#else
#define PREFETCH_R(addr)  __builtin_prefetch((addr), 0, 3)
#define PREFETCH_W(addr)  __builtin_prefetch((addr), 1, 0)
#endif

void streaming_store(double *dst, const double *src, size_t n);

void numa_set_policy(numa_policy_t policy);

void *numa_alloc_interleaved(size_t size);

void numa_first_touch_init(void *ptr, size_t size);

double measure_cache_line(size_t stride, size_t iters);

void cache_line_detect(size_t *line_size);

size_t optimal_block_size(size_t cache_size, size_t elem_size);

void matmul_blocked_explicit(const double *a, const double *b, double *c,
                              int n, int bs);

void matmul_cache_oblivious(const double *a, const double *b, double *c,
                             int n, int threshold);

#endif
