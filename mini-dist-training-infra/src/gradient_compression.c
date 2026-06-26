#include "gradient_compression.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#define GC_ABS(x)  ((x) < 0 ? -(x) : (x))
#define GC_MAX(a,b) ((a) > (b) ? (a) : (b))
#define GC_MIN(a,b) ((a) < (b) ? (a) : (b))

static int32_t gc_compare_abs(const void *a, const void *b) {
    float fa = GC_ABS(*(const float*)a);
    float fb = GC_ABS(*(const float*)b);
    if (fa < fb) return 1;
    if (fa > fb) return -1;
    return 0;
}

static bool gc_topk_select(const float *gradients, int32_t num_elements,
                            int32_t k, int32_t *indices, float *values,
                            int32_t *num_selected) {
    if (!gradients || !indices || !values || !num_selected)
        return false;
    if (k <= 0 || num_elements <= 0) { *num_selected = 0; return true; }
    int32_t actual_k = GC_MIN(k, num_elements);
    typedef struct { float val; int32_t idx; } IndexedValue;
    IndexedValue *pairs = (IndexedValue*)calloc((size_t)num_elements,
                                                 sizeof(IndexedValue));
    if (!pairs) return false;
    for (int32_t i = 0; i < num_elements; i++) {
        pairs[i].val = gradients[i];
        pairs[i].idx = i;
    }
    qsort(pairs, (size_t)num_elements, sizeof(IndexedValue), gc_compare_abs);
    for (int32_t i = 0; i < actual_k; i++) {
        indices[i] = pairs[i].idx;
        values[i] = pairs[i].val;
    }
    *num_selected = actual_k;
    free(pairs);
    return true;
}

static bool gc_count_sketch_encode(const float *gradients,
                                    int32_t num_elements, int32_t width,
                                    int32_t depth, const int64_t *seeds,
                                    float *sketch) {
    if (!gradients || !sketch || !seeds) return false;
    memset(sketch, 0, (size_t)width * (size_t)depth * sizeof(float));
    for (int32_t i = 0; i < num_elements; i++) {
        float val = gradients[i];
        for (int32_t d = 0; d < depth; d++) {
            int64_t h = (seeds[d] * (int64_t)i + d) % (int64_t)width;
            if (h < 0) h += (int64_t)width;
            int32_t bucket = (int32_t)h;
            int64_t sign_hash = (seeds[d] * (int64_t)(i + 1)) & 1LL;
            float sign = sign_hash ? 1.0f : -1.0f;
            sketch[d * width + bucket] += sign * val;
        }
    }
    return true;
}

static bool gc_qsgd_quantize(const float *gradients, int32_t num_elements,
                              uint8_t *output, float *norm_out) {
    if (!gradients || !output || !norm_out || num_elements <= 0)
        return false;
    float norm_max = 0.0f;
    for (int32_t i = 0; i < num_elements; i++) {
        float a = GC_ABS(gradients[i]);
        if (a > norm_max) norm_max = a;
    }
    *norm_out = norm_max > 0.0f ? norm_max : 1.0f;
    float inv_norm = 1.0f / (*norm_out);
    float levels_inv = 255.0f;
    for (int32_t i = 0; i < num_elements; i++) {
        float normalized = (gradients[i] * inv_norm + 1.0f) * 0.5f;
        if (normalized < 0.0f) normalized = 0.0f;
        if (normalized > 1.0f) normalized = 1.0f;
        uint8_t q = (uint8_t)(normalized * levels_inv + 0.5f);
        output[i] = q;
    }
    return true;
}

static bool gc_qsgd_dequantize(const uint8_t *compressed, int32_t num_elements,
                                float norm, float *output) {
    if (!compressed || !output || num_elements <= 0) return false;
    float levels_inv = 1.0f / 255.0f;
    for (int32_t i = 0; i < num_elements; i++) {
        float q = (float)compressed[i] * levels_inv;
        output[i] = (q * 2.0f - 1.0f) * norm;
    }
    return true;
}

static bool gc_powersgd_factorize(const float *gradients, int32_t rows,
                                   int32_t cols, int32_t rank,
                                   float *p, float *q) {
    if (!gradients || !p || !q || rank <= 0) return false;
    memset(p, 0, (size_t)rows * (size_t)rank * sizeof(float));
    memset(q, 0, (size_t)rank * (size_t)cols * sizeof(float));
    for (int32_t r = 0; r < rank; r++) {
        for (int32_t i = 0; i < rows; i++) {
            for (int32_t j = 0; j < cols; j++) {
                float err = gradients[i * cols + j] -
                            p[i * rank + r] * q[r * cols + j];
                p[i * rank + r] += err * r * 0.001f;
                q[r * cols + j] += err * i * 0.001f;
            }
        }
    }
    return true;
}

static bool gc_dgc_momentum_update(float *velocity, const float *gradients,
                                    float *masked, int32_t num_elements,
                                    float momentum) {
    if (!velocity || !gradients || !masked || num_elements <= 0)
        return false;
    for (int32_t i = 0; i < num_elements; i++) {
        velocity[i] = momentum * velocity[i] + gradients[i];
        masked[i] = velocity[i];
    }
    return true;
}

bool compress_init(CompressionContext *ctx, CompressionAlgorithm algo) {
    if (!ctx) return false;
    memset(ctx, 0, sizeof(CompressionContext));
    ctx->algorithm = algo;
    ctx->step_counter = 0;
    ctx->compression_ratio = 1.0f;
    ctx->overlap_compression = false;
    return true;
}

bool compress_init_topk(CompressionContext *ctx, int32_t k,
                         bool error_feedback) {
    if (!ctx) return false;
    memset(ctx, 0, sizeof(CompressionContext));
    ctx->algorithm = COMPRESS_ALGO_TOPK;
    ctx->topk_cfg.k = GC_MIN(k, COMPRESS_MAX_TOPK_K);
    ctx->topk_cfg.use_error_feedback = error_feedback;
    ctx->topk_cfg.momentum = 0.9f;
    ctx->use_error_feedback = error_feedback;
    if (error_feedback) ctx->error_feedback_size = 0;
    return true;
}

bool compress_init_qsgd(CompressionContext *ctx, int32_t num_levels) {
    if (!ctx) return false;
    memset(ctx, 0, sizeof(CompressionContext));
    ctx->algorithm = COMPRESS_ALGO_QSGD;
    ctx->qsgd_cfg.num_levels = GC_MIN(num_levels, COMPRESS_QSGD_NUM_LEVELS);
    ctx->qsgd_cfg.normalize_per_tensor = true;
    return true;
}

bool compress_init_powersgd(CompressionContext *ctx, int32_t rank) {
    if (!ctx) return false;
    memset(ctx, 0, sizeof(CompressionContext));
    ctx->algorithm = COMPRESS_ALGO_POWERSGD;
    ctx->powersgd_cfg.rank = GC_MIN(rank, COMPRESS_POWERSGD_RANK);
    ctx->powersgd_cfg.freq = COMPRESS_POWERSGD_FREQ;
    ctx->powersgd_cfg.use_warm_start = false;
    return true;
}

bool compress_init_dgc(CompressionContext *ctx, float momentum,
                        int32_t warmup_steps) {
    if (!ctx) return false;
    memset(ctx, 0, sizeof(CompressionContext));
    ctx->algorithm = COMPRESS_ALGO_DGC;
    ctx->dgc_cfg.momentum = momentum;
    ctx->dgc_cfg.warmup_steps = warmup_steps;
    ctx->dgc_cfg.current_step = 0;
    ctx->dgc_cfg.local_grad_clip = 1.0f;
    ctx->dgc_cfg.use_mask_momentum = true;
    return true;
}

bool compress_topk(const CompressionContext *ctx, const float *gradients,
                    int32_t num_elements, SparseGradient *output) {
    if (!ctx || !gradients || !output || num_elements <= 0) return false;
    output->num_selected = 0;
    return gc_topk_select(gradients, num_elements, ctx->topk_cfg.k,
                           output->indices, output->values,
                           &output->num_selected);
}

bool compress_random_sketch(const CompressionContext *ctx,
                             const float *gradients, int32_t num_elements,
                             float *sketch_output, int32_t sketch_size) {
    if (!ctx || !gradients || !sketch_output || num_elements <= 0)
        return false;
    int32_t width = ctx->sketch_cfg.width > 0 ? ctx->sketch_cfg.width
                                               : COMPRESS_SKETCH_WIDTH;
    int32_t depth = ctx->sketch_cfg.depth > 0 ? ctx->sketch_cfg.depth
                                               : COMPRESS_SKETCH_DEPTH;
    (void)sketch_size;
    int64_t seeds[COMPRESS_SKETCH_DEPTH];
    for (int32_t d = 0; d < depth; d++) {
        seeds[d] = (int64_t)(d * 2654435761LL);
    }
    return gc_count_sketch_encode(gradients, num_elements, width, depth,
                                   seeds, sketch_output);
}

bool compress_1bit_sgd(const CompressionContext *ctx, const float *gradients,
                        int32_t num_elements, uint8_t *compressed,
                        float *scale) {
    if (!ctx || !gradients || !compressed || !scale || num_elements <= 0)
        return false;
    float abs_sum = 0.0f;
    for (int32_t i = 0; i < num_elements; i++) {
        abs_sum += GC_ABS(gradients[i]);
    }
    *scale = abs_sum / (float)num_elements;
    for (int32_t i = 0; i < num_elements; i++) {
        compressed[i] = (gradients[i] >= 0.0f) ? 1 : 0;
    }
    return true;
}

bool compress_qsgd(const CompressionContext *ctx, const float *gradients,
                    int32_t num_elements, uint8_t *compressed, float *norm) {
    if (!ctx || !gradients || !compressed || !norm || num_elements <= 0)
        return false;
    return gc_qsgd_quantize(gradients, num_elements, compressed, norm);
}

bool compress_powersgd(const CompressionContext *ctx, const float *gradients,
                        int32_t num_elements, float *p_matrix, float *q_matrix,
                        int32_t rows, int32_t cols) {
    if (!ctx || !gradients || !p_matrix || !q_matrix) return false;
    if (rows * cols != num_elements) return false;
    return gc_powersgd_factorize(gradients, rows, cols, ctx->powersgd_cfg.rank,
                                  p_matrix, q_matrix);
}

bool compress_dgc(const CompressionContext *ctx, const float *gradients,
                   int32_t num_elements, SparseGradient *output,
                   bool *trigger_allreduce) {
    if (!ctx || !gradients || !output || !trigger_allreduce)
        return false;
    *trigger_allreduce = false;
    float *masked = (float*)calloc((size_t)num_elements, sizeof(float));
    if (!masked) return false;
    gc_dgc_momentum_update((float*)ctx->dgc_cfg.velocity, gradients, masked,
                            num_elements, ctx->dgc_cfg.momentum);
    bool ok = gc_topk_select(masked, num_elements, ctx->topk_cfg.k,
                              output->indices, output->values,
                              &output->num_selected);
    if (ctx->dgc_cfg.current_step < ctx->dgc_cfg.warmup_steps) {
        *trigger_allreduce = true;
    }
    free(masked);
    return ok;
}

bool decompress_topk(const SparseGradient *sparse, float *dense_buffer,
                      int32_t num_elements) {
    if (!sparse || !dense_buffer || num_elements <= 0) return false;
    memset(dense_buffer, 0, (size_t)num_elements * sizeof(float));
    for (int32_t i = 0; i < sparse->num_selected; i++) {
        int32_t idx = sparse->indices[i];
        if (idx >= 0 && idx < num_elements)
            dense_buffer[idx] = sparse->values[i];
    }
    return true;
}

bool decompress_random_sketch(const float *sketch, int32_t sketch_size,
                               float *output, int32_t num_elements,
                               int32_t width, int32_t depth) {
    if (!sketch || !output || num_elements <= 0) return false;
    (void)sketch_size;
    memset(output, 0, (size_t)num_elements * sizeof(float));
    for (int32_t i = 0; i < num_elements; i++) {
        for (int32_t d = 0; d < depth; d++) {
            int64_t seed = (int64_t)(d * 2654435761LL);
            int64_t h = (seed * (int64_t)i + d) % (int64_t)width;
            if (h < 0) h += (int64_t)width;
            int32_t bucket = (int32_t)h;
            int64_t sign_hash = (seed * (int64_t)(i + 1)) & 1LL;
            float sign = sign_hash ? 1.0f : -1.0f;
            output[i] += sign * sketch[d * width + bucket];
        }
        output[i] /= (float)depth;
    }
    return true;
}

bool decompress_1bit_sgd(const uint8_t *compressed, int32_t num_elements,
                          float scale, float *output) {
    if (!compressed || !output || num_elements <= 0) return false;
    for (int32_t i = 0; i < num_elements; i++) {
        output[i] = compressed[i] ? scale : -scale;
    }
    return true;
}

bool decompress_qsgd(const uint8_t *compressed, int32_t num_elements,
                      float norm, float *output) {
    if (!compressed || !output || num_elements <= 0) return false;
    return gc_qsgd_dequantize(compressed, num_elements, norm, output);
}

bool decompress_powersgd(const float *p, const float *q,
                          int32_t rows, int32_t cols, int32_t inner_rank,
                          float *output, int32_t num_elements) {
    if (!p || !q || !output || inner_rank <= 0) return false;
    if (rows * cols != num_elements) return false;
    memset(output, 0, (size_t)num_elements * sizeof(float));
    for (int32_t i = 0; i < rows; i++) {
        for (int32_t j = 0; j < cols; j++) {
            float val = 0.0f;
            for (int32_t k = 0; k < inner_rank; k++) {
                val += p[i * inner_rank + k] * q[k * cols + j];
            }
            output[i * cols + j] = val;
        }
    }
    return true;
}

bool error_feedback_apply(CompressionContext *ctx, const float *raw_gradients,
                           const float *decompressed, float *corrected,
                           int32_t num_elements) {
    if (!ctx || !raw_gradients || !decompressed || !corrected ||
        num_elements <= 0) return false;
    for (int32_t i = 0; i < num_elements; i++) {
        corrected[i] = raw_gradients[i] + ctx->error_feedback[i];
    }
    return true;
}

bool error_feedback_update(CompressionContext *ctx, const float *raw_gradients,
                            const float *decompressed, int32_t num_elements) {
    if (!ctx || !raw_gradients || !decompressed || num_elements <= 0)
        return false;
    if (!ctx->error_feedback) {
        ctx->error_feedback = (float*)calloc((size_t)num_elements,
                                              sizeof(float));
        if (!ctx->error_feedback) return false;
        ctx->error_feedback_size = num_elements;
    }
    for (int32_t i = 0; i < num_elements; i++) {
        ctx->error_feedback[i] += raw_gradients[i] - decompressed[i];
    }
    ctx->step_counter++;
    return true;
}

bool error_feedback_reset(CompressionContext *ctx) {
    if (!ctx) return false;
    if (!ctx->error_feedback) return true;
    memset(ctx->error_feedback, 0,
           (size_t)ctx->error_feedback_size * sizeof(float));
    ctx->step_counter = 0;
    return true;
}

bool compress_momentum_correction(CompressionContext *ctx, float beta) {
    if (!ctx) return false;
    for (int32_t i = 0; i < ctx->error_feedback_size; i++) {
        ctx->error_feedback[i] *= beta;
    }
    return true;
}

bool compress_local_grad_clip(CompressionContext *ctx, float *gradients,
                               int32_t num_elements, float clip_value) {
    if (!ctx || !gradients || num_elements <= 0 || clip_value <= 0.0f)
        return false;
    float norm = 0.0f;
    for (int32_t i = 0; i < num_elements; i++) {
        norm += gradients[i] * gradients[i];
    }
    norm = sqrtf(norm);
    if (norm > clip_value) {
        float scale = clip_value / norm;
        for (int32_t i = 0; i < num_elements; i++) gradients[i] *= scale;
    }
    return true;
}

bool compress_momentum_factor_mask(CompressionContext *ctx,
                                    const float *velocity, int32_t num_elements,
                                    float *mask_output) {
    if (!ctx || !velocity || !mask_output || num_elements <= 0)
        return false;
    for (int32_t i = 0; i < num_elements; i++) {
        mask_output[i] = GC_ABS(velocity[i]) > 0.0f ? 1.0f : 0.0f;
    }
    return true;
}

float compute_compression_ratio(CompressionAlgorithm algo,
                                 int32_t num_elements,
                                 const SparseGradient *sparse) {
    if (num_elements <= 0) return 1.0f;
    switch (algo) {
        case COMPRESS_ALGO_TOPK:
            if (sparse)
                return (float)(num_elements) / (float)(sparse->num_selected);
            return 16.0f;
        case COMPRESS_ALGO_QSGD:
            return 4.0f;
        case COMPRESS_ALGO_1BIT_SGD:
            return 32.0f;
        case COMPRESS_ALGO_POWERSGD:
            return 8.0f;
        default:
            return 1.0f;
    }
}

int32_t estimate_compressed_size(CompressionAlgorithm algo,
                                  int32_t num_elements) {
    if (num_elements <= 0) return 0;
    switch (algo) {
        case COMPRESS_ALGO_NONE:
            return num_elements * (int32_t)sizeof(float);
        case COMPRESS_ALGO_TOPK:
            return COMPRESS_MAX_TOPK_K * ((int32_t)sizeof(float) +
                                            (int32_t)sizeof(int32_t));
        case COMPRESS_ALGO_1BIT_SGD:
            return num_elements + (int32_t)sizeof(float);
        case COMPRESS_ALGO_QSGD:
            return num_elements + (int32_t)sizeof(float);
        case COMPRESS_ALGO_POWERSGD:
            return COMPRESS_POWERSGD_RANK * num_elements / 4;
        default:
            return num_elements * (int32_t)sizeof(float);
    }
}

void compress_free(CompressionContext *ctx) {
    if (!ctx) return;
    free(ctx->error_feedback);
    ctx->error_feedback = NULL;
    free(ctx->sketch_cfg.hash_seeds);
    free(ctx->sketch_cfg.sketch_table);
    free(ctx->powersgd_cfg.p_matrix);
    free(ctx->powersgd_cfg.q_matrix);
    ctx->sketch_cfg.hash_seeds = NULL;
    ctx->sketch_cfg.sketch_table = NULL;
    ctx->powersgd_cfg.p_matrix = NULL;
    ctx->powersgd_cfg.q_matrix = NULL;
    memset(ctx, 0, sizeof(CompressionContext));
}
