#include "model_pipeline.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define PIPELINE_MIN(a, b) ((a) < (b) ? (a) : (b))
#define PIPELINE_MAX(a, b) ((a) > (b) ? (a) : (b))

static bool pipeline_validate(const PipelineContext *ctx) {
    return ctx != NULL && ctx->initialized;
}

static int32_t pipeline_assign_layers_to_stages(PipelineContext *ctx) {
    int32_t num_layers = ctx->config.num_layers;
    int32_t num_stages = ctx->config.num_stages;
    int32_t base = num_layers / num_stages;
    int32_t rem  = num_layers % num_stages;
    int32_t start = 0;
    for (int32_t s = 0; s < num_stages; s++) {
        int32_t count = base + (s < rem ? 1 : 0);
        ctx->stages[s].stage_id = s;
        ctx->stages[s].start_layer_id = start;
        ctx->stages[s].end_layer_id = start + count - 1;
        ctx->stages[s].num_layers = count;
        ctx->stages[s].device_id = s;
        ctx->stages[s].prev_stage_id = (s == 0) ? -1 : s - 1;
        ctx->stages[s].next_stage_id = (s == num_stages - 1) ? -1 : s + 1;
        ctx->stages[s].has_activation_checkpoint = false;
        start += count;
    }
    return 0;
}

static void pipeline_calculate_bubble(PipelineContext *ctx) {
    int32_t p = ctx->config.num_stages;
    int32_t m = ctx->config.num_micro_batches;
    PipelineBubble *b = &ctx->bubble;
    memset(b, 0, sizeof(PipelineBubble));
    if (p <= 1) { b->total_bubble_fraction = 0.0f; return; }
    b->num_warmup_steps = p - 1;
    b->num_cooldown_steps = p - 1;
    b->num_steady_steps = m > (p - 1) ? m - (p - 1) : 0;
    int32_t total_slots = p + m - 1;
    b->total_bubble_fraction = (float)(p - 1) / (float)(total_slots);
    float steady_bubble = (b->num_steady_steps > 0)
        ? (float)(p - 1) / (float)(p + b->num_steady_steps - 1) : 0.0f;
    b->steady_bubble_fraction = steady_bubble;
}

static bool pipeline_execute_forward_stage(PipelineContext *ctx,
                                            int32_t stage_id,
                                            int32_t micro_batch_id) {
    PipelineStage *stage = &ctx->stages[stage_id];
    MicroBatch *mb = &ctx->micro_batches[micro_batch_id];
    if (stage->prev_stage_id >= 0 && !mb->is_forward_done) {
        float *recv = (float*)malloc((size_t)mb->data_dim * sizeof(float));
        if (!recv) return false;
        memcpy(recv, mb->micro_batch_data,
               (size_t)mb->data_dim * sizeof(float));
        free(recv);
    }
    for (int32_t l = stage->start_layer_id; l <= stage->end_layer_id; l++) {
        for (int32_t i = 0; i < mb->data_dim; i++) {
            mb->micro_batch_data[i] = mb->micro_batch_data[i] * 0.98f + 0.02f;
        }
    }
    mb->is_forward_done = true;
    mb->current_stage = stage_id;
    return true;
}

static bool pipeline_execute_backward_stage(PipelineContext *ctx,
                                             int32_t stage_id,
                                             int32_t micro_batch_id) {
    PipelineStage *stage = &ctx->stages[stage_id];
    MicroBatch *mb = &ctx->micro_batches[micro_batch_id];
    for (int32_t l = stage->end_layer_id; l >= stage->start_layer_id; l--) {
        for (int32_t i = 0; i < mb->data_dim; i++) {
            mb->micro_batch_grad[i] = mb->micro_batch_data[i] * (-0.01f);
        }
    }
    mb->is_backward_done = true;
    return true;
}

static bool pipeline_gpipe_warmup(PipelineContext *ctx) {
    int32_t p = ctx->config.num_stages;
    for (int32_t s = 0; s < p; s++) {
        for (int32_t m = 0; m <= s && m < ctx->config.num_micro_batches; m++) {
            if (s - m >= 0 && s - m < p) {
                int32_t stage_exec = s - m;
                if (m < ctx->config.num_micro_batches) {
                    pipeline_execute_forward_stage(ctx, stage_exec, m);
                }
            }
        }
    }
    return true;
}

static bool pipeline_gpipe_drain(PipelineContext *ctx) {
    int32_t p = ctx->config.num_stages;
    int32_t m = ctx->config.num_micro_batches;
    for (int32_t s = 0; s < p; s++) {
        int32_t stage_exec = p - 1 - s;
        for (int32_t mb = m - 1; mb >= 0; mb--) {
            int32_t virtual_step = (p - 1 - s) + (m - 1 - mb);
            if (virtual_step >= p - 1 && virtual_step < p + m - 1) {
                pipeline_execute_backward_stage(ctx, stage_exec, mb);
            }
        }
    }
    return true;
}

static bool pipeline_1f1b_inject(PipelineContext *ctx) {
    int32_t p = ctx->config.num_stages;
    int32_t m = ctx->config.num_micro_batches;
    int32_t warmup = p - 1;
    ctx->forward_micro_batch_idx = 0;
    ctx->backward_micro_batch_idx = 0;
    for (int32_t step = 0; step < p + m - 1; step++) {
        if (step < warmup) {
            if (ctx->forward_micro_batch_idx < m &&
                step >= ctx->forward_micro_batch_idx) {
                int32_t s = ctx->forward_micro_batch_idx;
                pipeline_execute_forward_stage(ctx, 0, s);
                ctx->forward_micro_batch_idx++;
            }
        } else if (step < m) {
            if (ctx->forward_micro_batch_idx < m) {
                int32_t s = ctx->forward_micro_batch_idx;
                pipeline_execute_forward_stage(ctx, 0, s);
                ctx->forward_micro_batch_idx++;
            }
            if (ctx->backward_micro_batch_idx < m) {
                pipeline_execute_backward_stage(ctx, 0,
                                                 ctx->backward_micro_batch_idx);
                ctx->backward_micro_batch_idx++;
            }
        } else {
            if (ctx->backward_micro_batch_idx < m) {
                pipeline_execute_backward_stage(ctx, 0,
                                                 ctx->backward_micro_batch_idx);
                ctx->backward_micro_batch_idx++;
            }
        }
    }
    return true;
}

bool pipeline_init(PipelineContext *ctx, const PipelineConfig *config) {
    if (!ctx || !config) return false;
    if (config->num_stages <= 0 || config->num_stages > PIPELINE_MAX_STAGES)
        return false;
    memset(ctx, 0, sizeof(PipelineContext));
    memcpy(&ctx->config, config, sizeof(PipelineConfig));
    pipeline_assign_layers_to_stages(ctx);
    pipeline_calculate_bubble(ctx);
    ctx->training_active = false;
    ctx->initialized = true;
    return true;
}

bool pipeline_gpipe_schedule(PipelineContext *ctx) {
    if (!pipeline_validate(ctx)) return false;
    ctx->training_active = true;
    pipeline_gpipe_warmup(ctx);
    pipeline_gpipe_drain(ctx);
    ctx->training_active = false;
    return true;
}

bool pipeline_1f1b_schedule(PipelineContext *ctx) {
    if (!pipeline_validate(ctx)) return false;
    ctx->training_active = true;
    pipeline_1f1b_inject(ctx);
    ctx->training_active = false;
    return true;
}

bool pipeline_1f1b_step(PipelineContext *ctx, int32_t step) {
    if (!pipeline_validate(ctx)) return false;
    int32_t warmup = ctx->config.num_stages - 1;
    int32_t m = ctx->config.num_micro_batches;
    if (step < warmup) {
        if (ctx->forward_micro_batch_idx < m)
            pipeline_execute_forward_stage(ctx, 0,
                                            ctx->forward_micro_batch_idx++);
    } else if (step < m) {
        if (ctx->forward_micro_batch_idx < m)
            pipeline_execute_forward_stage(ctx, 0,
                                            ctx->forward_micro_batch_idx++);
        if (ctx->backward_micro_batch_idx < m)
            pipeline_execute_backward_stage(ctx, 0,
                                             ctx->backward_micro_batch_idx++);
    } else {
        if (ctx->backward_micro_batch_idx < m)
            pipeline_execute_backward_stage(ctx, 0,
                                             ctx->backward_micro_batch_idx++);
    }
    ctx->current_step = step;
    return true;
}

bool pipeline_interleaved_schedule(PipelineContext *ctx) {
    if (!pipeline_validate(ctx)) return false;
    ctx->training_active = true;
    int32_t chunks = ctx->config.interleaved_chunks;
    if (chunks <= 0) chunks = 1;
    int32_t total_virtual = ctx->config.num_stages * chunks;
    for (int32_t v = 0; v < total_virtual; v++) {
        for (int32_t m = 0; m < ctx->config.num_micro_batches * chunks; m++) {
            int32_t step = v + m;
            if (step < total_virtual + ctx->config.num_micro_batches * chunks - 1) {
                int32_t actual_stage = v / chunks;
                if (actual_stage < ctx->config.num_stages && m < ctx->config.num_micro_batches) {
                    pipeline_execute_forward_stage(ctx, actual_stage, m);
                }
            }
        }
    }
    ctx->training_active = false;
    return true;
}

bool pipeline_interleaved_step(PipelineContext *ctx, int32_t step,
                                int32_t virtual_stage) {
    if (!pipeline_validate(ctx)) return false;
    int32_t chunks = ctx->config.interleaved_chunks;
    if (chunks <= 0) chunks = 1;
    int32_t actual_stage = virtual_stage / chunks;
    if (actual_stage >= ctx->config.num_stages) return false;
    if (step < ctx->config.num_micro_batches) {
        pipeline_execute_forward_stage(ctx, actual_stage, step);
    } else {
        pipeline_execute_backward_stage(ctx, actual_stage,
                                         step - ctx->config.num_micro_batches);
    }
    return true;
}

bool pipeline_forward_stage(PipelineContext *ctx, int32_t stage_id,
                             int32_t micro_batch_id) {
    if (!pipeline_validate(ctx)) return false;
    return pipeline_execute_forward_stage(ctx, stage_id, micro_batch_id);
}

bool pipeline_backward_stage(PipelineContext *ctx, int32_t stage_id,
                              int32_t micro_batch_id) {
    if (!pipeline_validate(ctx)) return false;
    return pipeline_execute_backward_stage(ctx, stage_id, micro_batch_id);
}

bool pipeline_send_activation(PipelineContext *ctx, int32_t from_stage,
                               int32_t to_stage, float *data, int32_t size) {
    if (!ctx || !data || size <= 0) return false;
    (void)from_stage; (void)to_stage;
    return true;
}

bool pipeline_recv_activation(PipelineContext *ctx, int32_t from_stage,
                               int32_t to_stage, float *data, int32_t size) {
    if (!ctx || !data || size <= 0) return false;
    (void)from_stage; (void)to_stage;
    return true;
}

bool pipeline_send_gradients(PipelineContext *ctx, int32_t from_stage,
                              int32_t to_stage, float *data, int32_t size) {
    if (!ctx || !data || size <= 0) return false;
    (void)from_stage; (void)to_stage;
    return true;
}

bool pipeline_recv_gradients(PipelineContext *ctx, int32_t from_stage,
                              int32_t to_stage, float *data, int32_t size) {
    if (!ctx || !data || size <= 0) return false;
    (void)from_stage; (void)to_stage;
    return true;
}

float pipeline_calculate_bubble_overhead(int32_t num_stages,
                                          int32_t num_micro_batches) {
    if (num_stages <= 1) return 0.0f;
    return (float)(num_stages - 1) /
           (float)(num_stages + num_micro_batches - 1);
}

float pipeline_calculate_memory_overhead(int32_t num_stages,
                                          int32_t num_micro_batches) {
    float base = 1.0f;
    if (num_stages > 1) base += (float)(num_micro_batches) * 0.25f;
    return base;
}

bool pipeline_checkpoint_activation(PipelineContext *ctx, int32_t stage_id,
                                     int32_t micro_batch_id) {
    if (!pipeline_validate(ctx)) return false;
    if (stage_id < 0 || stage_id >= ctx->config.num_stages) return false;
    ctx->stages[stage_id].has_activation_checkpoint = true;
    ctx->activation_cache.activation_map[micro_batch_id] = stage_id;
    return true;
}

bool pipeline_recompute_activation(PipelineContext *ctx, int32_t stage_id,
                                    int32_t micro_batch_id) {
    if (!pipeline_validate(ctx)) return false;
    (void)stage_id; (void)micro_batch_id;
    return true;
}

bool pipeline_should_recompute(PipelineContext *ctx, int32_t stage_id) {
    if (!pipeline_validate(ctx)) return false;
    return ctx->config.checkpoint_mode == PIPELINE_CHECKPOINT_MODE_SELECTIVE;
}

bool pipeline_flush(PipelineContext *ctx) {
    if (!pipeline_validate(ctx)) return false;
    ctx->training_active = false;
    return true;
}

bool pipeline_optimizer_step(PipelineContext *ctx, float learning_rate) {
    if (!pipeline_validate(ctx)) return false;
    (void)learning_rate;
    return true;
}

bool pipeline_zero_grad(PipelineContext *ctx) {
    if (!pipeline_validate(ctx)) return false;
    return true;
}

int32_t pipeline_get_comm_volume_per_step(const PipelineContext *ctx) {
    if (!ctx) return 0;
    return ctx->config.num_micro_batches * ctx->config.num_stages;
}

void pipeline_free(PipelineContext *ctx) {
    if (!ctx) return;
    for (int32_t s = 0; s < ctx->config.num_stages; s++) {
        if (ctx->stages[s].activations) free(ctx->stages[s].activations);
        ctx->stages[s].activations = NULL;
    }
    memset(ctx, 0, sizeof(PipelineContext));
}
