#ifndef MINI_GRADIENT_COMPRESSION_H
#define MINI_GRADIENT_COMPRESSION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define COMPRESS_MAX_TOPK_K       1024
#define COMPRESS_SKETCH_WIDTH     8192
#define COMPRESS_SKETCH_DEPTH     7
#define COMPRESS_QSGD_NUM_LEVELS  256
#define COMPRESS_POWERSGD_RANK    8
#define COMPRESS_POWERSGD_FREQ    16
#define COMPRESS_DGC_MOMENTUM     0.9f
#define COMPRESS_DGC_WARMUP_STEPS 400
#define COMPRESS_ERROR_FB_CAP     (256 * 1024 * 1024)

typedef enum {
    COMPRESS_ALGO_NONE          = 0,
    COMPRESS_ALGO_TOPK          = 1,
    COMPRESS_ALGO_RANDOM_SKETCH = 2,
    COMPRESS_ALGO_1BIT_SGD      = 3,
    COMPRESS_ALGO_QSGD          = 4,
    COMPRESS_ALGO_POWERSGD      = 5,
    COMPRESS_ALGO_DGC           = 6,
    COMPRESS_ALGO_COUNT
} CompressionAlgorithm;

typedef struct {
    int32_t   k;
    bool      accumulate_small_locally;
    float     error_memory[COMPRESS_MAX_TOPK_K];
    int32_t   error_memory_size;
    bool      use_error_feedback;
    float     momentum;
} TopKConfig;

typedef struct {
    int32_t   width;
    int32_t   depth;
    int64_t  *hash_seeds;
    float    *sketch_table;
    bool      conservative_update;
    int32_t   num_hashes;
} CountSketchConfig;

typedef struct {
    int32_t   num_levels;
    float     quantile_min;
    float     quantile_max;
    bool      normalize_per_tensor;
    float     level_boundaries[COMPRESS_QSGD_NUM_LEVELS];
    bool      use_optimal_quantization;
} QsgdConfig;

typedef struct {
    int32_t   rank;
    int32_t   freq;
    float    *p_matrix;
    float    *q_matrix;
    int32_t   p_rows;
    int32_t   p_cols;
    int32_t   num_iterations;
    bool      use_warm_start;
    float    *warm_q;
    bool      error_feedback_enabled;
    float     error_feedback_weight;
} PowerSgdConfig;

typedef struct {
    float     momentum;
    float     velocity[COMPRESS_ERROR_FB_CAP];
    int32_t   velocity_size;
    float     local_grad_clip;
    float     momentum_factor_mask;
    int32_t   warmup_steps;
    int32_t   current_step;
    bool      use_nesterov;
    bool      use_mask_momentum;
} DeepGradientCompressionConfig;

typedef struct {
    int32_t   *indices;
    float     *values;
    int32_t    num_selected;
    int32_t    capacity;
} SparseGradient;

typedef struct {
    CompressionAlgorithm      algorithm;
    TopKConfig                topk_cfg;
    CountSketchConfig         sketch_cfg;
    QsgdConfig                qsgd_cfg;
    PowerSgdConfig            powersgd_cfg;
    DeepGradientCompressionConfig dgc_cfg;
    bool                      use_error_feedback;
    float                    *error_feedback;
    int32_t                   error_feedback_size;
    int32_t                   step_counter;
    float                     compression_ratio;
    bool                      overlap_compression;
} CompressionContext;

bool compress_init(CompressionContext *ctx, CompressionAlgorithm algo);
bool compress_init_topk(CompressionContext *ctx, int32_t k, bool error_feedback);
bool compress_init_qsgd(CompressionContext *ctx, int32_t num_levels);
bool compress_init_powersgd(CompressionContext *ctx, int32_t rank);
bool compress_init_dgc(CompressionContext *ctx, float momentum,
                        int32_t warmup_steps);

bool compress_topk(const CompressionContext *ctx, const float *gradients,
                    int32_t num_elements, SparseGradient *output);
bool compress_random_sketch(const CompressionContext *ctx,
                             const float *gradients, int32_t num_elements,
                             float *sketch_output, int32_t sketch_size);
bool compress_1bit_sgd(const CompressionContext *ctx, const float *gradients,
                        int32_t num_elements, uint8_t *compressed, float *scale);
bool compress_qsgd(const CompressionContext *ctx, const float *gradients,
                    int32_t num_elements, uint8_t *compressed, float *norm);
bool compress_powersgd(const CompressionContext *ctx, const float *gradients,
                        int32_t num_elements, float *p_matrix, float *q_matrix,
                        int32_t rows, int32_t cols);
bool compress_dgc(const CompressionContext *ctx, const float *gradients,
                   int32_t num_elements, SparseGradient *output,
                   bool *trigger_allreduce);

bool decompress_topk(const SparseGradient *sparse, float *dense_buffer,
                      int32_t num_elements);
bool decompress_random_sketch(const float *sketch, int32_t sketch_size,
                               float *output, int32_t num_elements,
                               int32_t width, int32_t depth);
bool decompress_1bit_sgd(const uint8_t *compressed, int32_t num_elements,
                          float scale, float *output);
bool decompress_qsgd(const uint8_t *compressed, int32_t num_elements,
                      float norm, float *output);
bool decompress_powersgd(const float *p, const float *q,
                          int32_t rows, int32_t cols, int32_t inner_rank,
                          float *output, int32_t num_elements);

bool error_feedback_apply(CompressionContext *ctx, const float *raw_gradients,
                           const float *decompressed, float *corrected,
                           int32_t num_elements);
bool error_feedback_update(CompressionContext *ctx, const float *raw_gradients,
                            const float *decompressed, int32_t num_elements);
bool error_feedback_reset(CompressionContext *ctx);

bool compress_momentum_correction(CompressionContext *ctx, float beta);
bool compress_local_grad_clip(CompressionContext *ctx, float *gradients,
                               int32_t num_elements, float clip_value);
bool compress_momentum_factor_mask(CompressionContext *ctx,
                                    const float *velocity, int32_t num_elements,
                                    float *mask_output);

float compute_compression_ratio(CompressionAlgorithm algo,
                                 int32_t num_elements,
                                 const SparseGradient *sparse);
int32_t estimate_compressed_size(CompressionAlgorithm algo,
                                  int32_t num_elements);

void compress_free(CompressionContext *ctx);

#endif
