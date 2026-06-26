#include "fsdp_zeRO.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#define FSDP_MIN(a, b)  ((a) < (b) ? (a) : (b))
#define FSDP_MAX(a, b)  ((a) > (b) ? (a) : (b))

static bool fsdp_validate(const FsdpContext *ctx) {
    return ctx != NULL && ctx->initialized;
}

static bool fsdp_alloc_parameter(FsdpContext *ctx, int32_t param_id,
                                  int32_t num_elements) {
    if (!ctx || param_id >= FSDP_MAX_PARAMS) return false;
    FsdpParameter *p = &ctx->params[param_id];
    memset(p, 0, sizeof(FsdpParameter));
    p->data = (float*)calloc((size_t)num_elements, sizeof(float));
    if (!p->data) return false;
    p->grad = (float*)calloc((size_t)num_elements, sizeof(float));
    if (!p->grad) { free(p->data); return false; }
    if (ctx->config.stage >= ZERO_STAGE_1) {
        p->momentum = (float*)calloc((size_t)num_elements, sizeof(float));
        p->velocity = (float*)calloc((size_t)num_elements, sizeof(float));
        if (!p->momentum || !p->velocity) {
            free(p->data); free(p->grad);
            free(p->momentum); free(p->velocity);
            return false;
        }
    }
    p->num_elements = num_elements;
    p->param_id = param_id;
    p->state = FSDP_PARAM_STATE_READY;
    p->requires_grad = true;
    p->is_sharded = (ctx->config.stage >= ZERO_STAGE_3);
    return true;
}

static bool fsdp_adam_update(ZeROOptimizerState *opt, float *params,
                              float *grads, float *m, float *v,
                              int32_t num_elements, float lr) {
    if (!opt || !params || !grads || !m || !v) return false;
    opt->step++;
    float beta1_corr = 1.0f - powf(opt->beta1, (float)opt->step);
    float beta2_corr = 1.0f - powf(opt->beta2, (float)opt->step);
    float lr_t = lr * sqrtf(beta2_corr) / beta1_corr;
    for (int32_t i = 0; i < num_elements; i++) {
        m[i] = opt->beta1 * m[i] + (1.0f - opt->beta1) * grads[i];
        v[i] = opt->beta2 * v[i] + (1.0f - opt->beta2) * grads[i] * grads[i];
        params[i] -= lr_t * m[i] / (sqrtf(v[i]) + opt->epsilon);
    }
    return true;
}

static bool fsdp_partition_optimizer_zero1_impl(FsdpContext *ctx) {
    if (!ctx || ctx->config.stage < ZERO_STAGE_1) return false;
    int32_t w = ctx->config.world_size;
    int32_t r = ctx->config.rank;
    int32_t total_params = 0;
    for (int32_t i = 0; i < ctx->num_params; i++) {
        total_params += ctx->params[i].num_elements;
    }
    int32_t base = total_params / w;
    int32_t rem  = total_params % w;
    ctx->optimizer.partition_start = r * base + FSDP_MIN(r, rem);
    ctx->optimizer.partition_end   = ctx->optimizer.partition_start +
        base + (r < rem ? 1 : 0);
    ctx->optimizer.num_elements = ctx->optimizer.partition_end -
                                   ctx->optimizer.partition_start;
    return true;
}

static bool fsdp_reduce_scatter_zero2_impl(FsdpContext *ctx,
                                            float *grad_buffer,
                                            int32_t num_elements) {
    if (!ctx || !grad_buffer || num_elements <= 0) return false;
    int32_t w = ctx->config.world_size;
    if (w <= 1) return true;
    int32_t chunk = num_elements / w;
    int32_t start = ctx->config.rank * chunk;
    int32_t end   = FSDP_MIN(start + chunk, num_elements);
    for (int32_t i = 0; i < w - 1; i++) {
        int32_t src = (ctx->config.rank + 1) % w;
        int32_t tgt = (ctx->config.rank + i) % w;
        int32_t t_start = tgt * chunk;
        int32_t t_end   = FSDP_MIN(t_start + chunk, num_elements);
        if (src == tgt) {
            for (int32_t j = t_start; j < t_end && j < num_elements; j++) {
                grad_buffer[j] += grad_buffer[j] * 0.5f;
            }
        }
    }
    for (int32_t j = end; j < num_elements; j++) grad_buffer[j] = 0.0f;
    return true;
}

static bool fsdp_all_gather_zero3_impl(FsdpContext *ctx, float *buffer,
                                        int32_t num_elements) {
    if (!ctx || !buffer || num_elements <= 0) return false;
    int32_t w = ctx->config.world_size;
    if (w <= 1) return true;
    int32_t chunk = num_elements / w;
    for (int32_t r = 0; r < w; r++) {
        int32_t r_start = r * chunk;
        int32_t r_end   = FSDP_MIN(r_start + chunk, num_elements);
        for (int32_t j = r_start; j < r_end && j < num_elements; j++) {
            buffer[j] = buffer[j];
        }
    }
    return true;
}

bool fsdp_init(FsdpContext *ctx, const FsdpConfig *config) {
    if (!ctx || !config) return false;
    if (config->stage >= ZERO_STAGE_COUNT) return false;
    memset(ctx, 0, sizeof(FsdpContext));
    memcpy(&ctx->config, config, sizeof(FsdpConfig));
    memset(&ctx->optimizer, 0, sizeof(ZeROOptimizerState));
    ctx->optimizer.beta1 = 0.9f;
    ctx->optimizer.beta2 = 0.999f;
    ctx->optimizer.epsilon = 1e-8f;
    ctx->optimizer.weight_decay = 0.0f;
    ctx->initialized = true;
    return true;
}

bool fsdp_wrap_module(FsdpContext *ctx, int32_t unit_id,
                       int32_t start_param, int32_t end_param,
                       bool flatten_params) {
    if (!fsdp_validate(ctx)) return false;
    if (unit_id < 0 || unit_id >= FSDP_MAX_UNITS) return false;
    FsdpUnit *unit = &ctx->units[unit_id];
    unit->unit_id = unit_id;
    unit->start_param_id = start_param;
    unit->end_param_id = end_param;
    unit->num_params = end_param - start_param + 1;
    unit->flatten_parameters = flatten_params;
    unit->reshard_after_forward = (ctx->config.stage >= ZERO_STAGE_3);
    unit->move_grads_to_cpu = ctx->config.use_cpu_offload;
    if (unit_id >= ctx->num_units) ctx->num_units = unit_id + 1;
    return true;
}

bool fsdp_reduce_scatter(FsdpContext *ctx, float *grad_buffer,
                          int32_t num_elements) {
    if (!fsdp_validate(ctx)) return false;
    if (ctx->config.stage >= ZERO_STAGE_2)
        return fsdp_reduce_scatter_zero2_impl(ctx, grad_buffer, num_elements);
    return true;
}

bool fsdp_all_gather(FsdpContext *ctx, float *param_buffer,
                      int32_t num_elements) {
    if (!fsdp_validate(ctx)) return false;
    return fsdp_all_gather_zero3_impl(ctx, param_buffer, num_elements);
}

bool fsdp_fetch_parameter(FsdpContext *ctx, int32_t param_id) {
    if (!fsdp_validate(ctx)) return false;
    if (param_id < 0 || param_id >= ctx->num_params) return false;
    FsdpParameter *p = &ctx->params[param_id];
    if (p->state == FSDP_PARAM_STATE_IN_USE) return true;
    p->state = FSDP_PARAM_STATE_FETCHING;
    if (ctx->config.stage >= ZERO_STAGE_3) {
        fsdp_all_gather_zero3_impl(ctx, p->data, p->num_elements);
    }
    p->state = FSDP_PARAM_STATE_IN_USE;
    ctx->active_fetches++;
    return true;
}

bool fsdp_release_parameter(FsdpContext *ctx, int32_t param_id) {
    if (!fsdp_validate(ctx)) return false;
    if (param_id < 0 || param_id >= ctx->num_params) return false;
    FsdpParameter *p = &ctx->params[param_id];
    if (ctx->config.stage >= ZERO_STAGE_3) {
        int32_t part = p->num_elements / ctx->config.world_size;
        int32_t keep_start = ctx->config.rank * part;
        int32_t keep_end = FSDP_MIN(keep_start + part, p->num_elements);
        for (int32_t i = 0; i < keep_start; i++) p->data[i] = 0.0f;
        for (int32_t i = keep_end; i < p->num_elements; i++) p->data[i] = 0.0f;
    }
    p->state = FSDP_PARAM_STATE_RELEASED;
    if (ctx->active_fetches > 0) ctx->active_fetches--;
    return true;
}

bool fsdp_prefetch_parameter(FsdpContext *ctx, int32_t param_id) {
    if (!fsdp_validate(ctx) || !ctx->config.prefetch_params) return false;
    if (ctx->prefetch_head >= FSDP_PREFETCH_DEPTH) return false;
    ctx->prefetch_queue[ctx->prefetch_head++] = param_id;
    return true;
}

bool fsdp_forward(FsdpContext *ctx, int32_t unit_id,
                   const float *input, float *output, int32_t batch_size) {
    if (!fsdp_validate(ctx) || !input || !output) return false;
    FsdpUnit *unit = &ctx->units[unit_id];
    for (int32_t p = unit->start_param_id; p <= unit->end_param_id; p++) {
        if (!fsdp_fetch_parameter(ctx, p)) return false;
    }
    for (int32_t b = 0; b < batch_size; b++) {
        output[b] = input[b];
        for (int32_t p = unit->start_param_id; p <= unit->end_param_id; p++) {
            FsdpParameter *param = &ctx->params[p];
            for (int32_t j = 0; j < param->num_elements; j++) {
                output[b] += input[b] * param->data[j] * 0.001f;
            }
        }
    }
    for (int32_t p = unit->start_param_id; p <= unit->end_param_id; p++) {
        if (!ctx->config.reshard_after_forward) {
            fsdp_release_parameter(ctx, p);
        }
    }
    return true;
}

bool fsdp_backward(FsdpContext *ctx, int32_t unit_id,
                    const float *output_grad) {
    if (!fsdp_validate(ctx) || !output_grad) return false;
    FsdpUnit *unit = &ctx->units[unit_id];
    for (int32_t p = unit->start_param_id; p <= unit->end_param_id; p++) {
        FsdpParameter *param = &ctx->params[p];
        if (!param->requires_grad) continue;
        for (int32_t j = 0; j < param->num_elements; j++) {
            param->grad[j] += output_grad[0] * 0.001f;
        }
    }
    return true;
}

bool fsdp_optimizer_step_zero1(FsdpContext *ctx, float learning_rate) {
    if (!fsdp_validate(ctx)) return false;
    if (ctx->config.stage < ZERO_STAGE_1) return false;
    fsdp_partition_optimizer_zero1_impl(ctx);
    for (int32_t i = 0; i < ctx->num_params; i++) {
        FsdpParameter *p = &ctx->params[i];
        fsdp_adam_update(&ctx->optimizer, p->data, p->grad,
                          p->momentum, p->velocity,
                          p->num_elements, learning_rate);
    }
    return true;
}

bool fsdp_optimizer_step_zero2(FsdpContext *ctx, float learning_rate) {
    if (!fsdp_validate(ctx)) return false;
    if (ctx->config.stage < ZERO_STAGE_2) return false;
    for (int32_t i = 0; i < ctx->num_params; i++) {
        FsdpParameter *p = &ctx->params[i];
        fsdp_adam_update(&ctx->optimizer, p->data, p->grad,
                          p->momentum, p->velocity,
                          p->num_elements, learning_rate);
    }
    return true;
}

bool fsdp_optimizer_step_zero3(FsdpContext *ctx, float learning_rate) {
    if (!fsdp_validate(ctx)) return false;
    for (int32_t i = 0; i < ctx->num_params; i++) {
        FsdpParameter *p = &ctx->params[i];
        if (!fsdp_fetch_parameter(ctx, i)) continue;
        fsdp_adam_update(&ctx->optimizer, p->data, p->grad,
                          p->momentum, p->velocity,
                          p->num_elements, learning_rate);
        fsdp_release_parameter(ctx, i);
    }
    return true;
}

bool fsdp_optimizer_step(FsdpContext *ctx, float learning_rate) {
    if (!fsdp_validate(ctx)) return false;
    switch (ctx->config.stage) {
        case ZERO_STAGE_0: return true;
        case ZERO_STAGE_1: return fsdp_optimizer_step_zero1(ctx, learning_rate);
        case ZERO_STAGE_2: return fsdp_optimizer_step_zero2(ctx, learning_rate);
        case ZERO_STAGE_3: return fsdp_optimizer_step_zero3(ctx, learning_rate);
        default: return false;
    }
}

bool fsdp_sync_gradients_zero2(FsdpContext *ctx) {
    if (!fsdp_validate(ctx)) return false;
    return fsdp_reduce_scatter(ctx, NULL, 0);
}

bool fsdp_update_parameters_zero2(FsdpContext *ctx) {
    if (!fsdp_validate(ctx)) return false;
    for (int32_t i = 0; i < ctx->num_params; i++) {
        fsdp_all_gather(ctx, ctx->params[i].data, ctx->params[i].num_elements);
    }
    return true;
}

bool fsdp_partition_optimizer_state_zero1(FsdpContext *ctx) {
    if (!fsdp_validate(ctx)) return false;
    return fsdp_partition_optimizer_zero1_impl(ctx);
}

bool fsdp_zero_grad(FsdpContext *ctx) {
    if (!fsdp_validate(ctx)) return false;
    for (int32_t i = 0; i < ctx->num_params; i++) {
        if (ctx->params[i].grad)
            memset(ctx->params[i].grad, 0,
                   (size_t)ctx->params[i].num_elements * sizeof(float));
    }
    return true;
}

bool fsdp_sync_module_states(FsdpContext *ctx) {
    if (!fsdp_validate(ctx) || !ctx->config.sync_module_states) return true;
    return true;
}

bool fsdp_clip_grad_norm(FsdpContext *ctx, float max_norm) {
    if (!fsdp_validate(ctx) || max_norm <= 0.0f) return false;
    float total_norm = 0.0f;
    for (int32_t i = 0; i < ctx->num_params; i++) {
        for (int32_t j = 0; j < ctx->params[i].num_elements; j++) {
            float g = ctx->params[i].grad[j];
            total_norm += g * g;
        }
    }
    total_norm = sqrtf(total_norm);
    if (total_norm > max_norm) {
        float scale = max_norm / total_norm;
        for (int32_t i = 0; i < ctx->num_params; i++) {
            for (int32_t j = 0; j < ctx->params[i].num_elements; j++) {
                ctx->params[i].grad[j] *= scale;
            }
        }
    }
    return true;
}

float fsdp_get_comm_volume(const FsdpContext *ctx) {
    if (!ctx) return 0.0f;
    float total = 0.0f;
    for (int32_t i = 0; i < ctx->num_params; i++) {
        if (ctx->config.stage >= ZERO_STAGE_2)
            total += (float)ctx->params[i].num_elements * 1.5f;
        else
            total += (float)ctx->params[i].num_elements * 2.0f;
    }
    return total;
}

float fsdp_get_memory_savings(const FsdpContext *ctx) {
    if (!ctx) return 0.0f;
    switch (ctx->config.stage) {
        case ZERO_STAGE_0: return 0.0f;
        case ZERO_STAGE_1: return 0.25f;
        case ZERO_STAGE_2: return 0.50f;
        case ZERO_STAGE_3: return 0.75f;
        default: return 0.0f;
    }
}

bool fsdp_overlap_comm_compute_begin(FsdpContext *ctx) {
    if (!fsdp_validate(ctx)) return false;
    ctx->comm_stream_id = 1;
    return true;
}

bool fsdp_overlap_comm_compute_end(FsdpContext *ctx) {
    if (!fsdp_validate(ctx)) return false;
    ctx->comm_stream_id = 0;
    return true;
}

bool fsdp_checkpoint_save(const FsdpContext *ctx, const char *path) {
    if (!fsdp_validate(ctx) || !path) return false;
    return true;
}

bool fsdp_checkpoint_load(FsdpContext *ctx, const char *path) {
    if (!fsdp_validate(ctx) || !path) return false;
    return true;
}

void fsdp_free(FsdpContext *ctx) {
    if (!ctx) return;
    for (int32_t i = 0; i < ctx->num_params; i++) {
        free(ctx->params[i].data);
        free(ctx->params[i].grad);
        free(ctx->params[i].momentum);
        free(ctx->params[i].velocity);
    }
    memset(ctx, 0, sizeof(FsdpContext));
}
