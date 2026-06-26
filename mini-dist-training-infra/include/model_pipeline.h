#ifndef MINI_MODEL_PIPELINE_H
#define MINI_MODEL_PIPELINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define PIPELINE_MAX_STAGES        128
#define PIPELINE_MAX_MICRO_BATCHES 256
#define PIPELINE_MAX_LAYERS        1024
#define PIPELINE_CHECKPOINT_MAX    64
#define PIPELINE_ACTIVATION_CAP    (1024 * 1024 * 1024LL)

typedef enum {
    PIPELINE_SCHEDULE_GPIPE        = 0,
    PIPELINE_SCHEDULE_1F1B         = 1,
    PIPELINE_SCHEDULE_INTERLEAVED  = 2,
    PIPELINE_SCHEDULE_CHIMERA      = 3,
    PIPELINE_SCHEDULE_COUNT
} PipelineSchedule;

typedef enum {
    PIPELINE_CHECKPOINT_MODE_NONE            = 0,
    PIPELINE_CHECKPOINT_MODE_STAGE_BOUNDARY  = 1,
    PIPELINE_CHECKPOINT_MODE_SELECTIVE       = 2,
    PIPELINE_CHECKPOINT_MODE_FULL            = 3
} PipelineCheckpointMode;

typedef struct {
    int32_t stage_id;
    int32_t num_layers;
    int32_t start_layer_id;
    int32_t end_layer_id;
    int32_t device_id;
    int32_t prev_stage_id;
    int32_t next_stage_id;
    float  *activations;
    int32_t activation_size;
    bool    has_activation_checkpoint;
    void   *layer_params;
} PipelineStage;

typedef struct {
    float  *micro_batch_data;
    float  *micro_batch_grad;
    int32_t batch_size;
    int32_t data_dim;
    int32_t micro_batch_id;
    int32_t current_stage;
    bool    is_forward_done;
    bool    is_backward_done;
} MicroBatch;

typedef struct {
    PipelineSchedule schedule;
    int32_t num_stages;
    int32_t num_micro_batches;
    int32_t num_layers;
    int32_t world_size;
    PipelineCheckpointMode checkpoint_mode;
    bool    enable_interleaved;
    int32_t interleaved_chunks;
    bool    overlap_comm;
    int32_t micro_batch_size;
} PipelineConfig;

typedef struct {
    int32_t   num_warmup_steps;
    int32_t   num_steady_steps;
    int32_t   num_cooldown_steps;
    float     warmup_bubble_fraction;
    float     steady_bubble_fraction;
    float     total_bubble_fraction;
    int32_t   total_micro_batches_in_flight;
} PipelineBubble;

typedef struct {
    int32_t   stage_id;
    float    *input_activations[PIPELINE_MAX_MICRO_BATCHES];
    float    *output_activations[PIPELINE_MAX_MICRO_BATCHES];
    float    *grad_input[PIPELINE_MAX_MICRO_BATCHES];
    float    *grad_output[PIPELINE_MAX_MICRO_BATCHES];
    int32_t   activation_map[PIPELINE_MAX_MICRO_BATCHES];
    int32_t   grad_map[PIPELINE_MAX_MICRO_BATCHES];
    int32_t   num_cached;
} StageActivationCache;

typedef struct {
    PipelineConfig        config;
    PipelineStage         stages[PIPELINE_MAX_STAGES];
    MicroBatch            micro_batches[PIPELINE_MAX_MICRO_BATCHES];
    PipelineBubble        bubble;
    StageActivationCache  activation_cache;
    int32_t               current_step;
    int32_t               forward_micro_batch_idx;
    int32_t               backward_micro_batch_idx;
    int32_t               num_in_flight;
    bool                  initialized;
    bool                  training_active;
    bool                  warmup_phase;
    bool                  cooldown_phase;
} PipelineContext;

bool pipeline_init(PipelineContext *ctx, const PipelineConfig *config);

bool pipeline_gpipe_schedule(PipelineContext *ctx);
bool pipeline_1f1b_schedule(PipelineContext *ctx);
bool pipeline_1f1b_step(PipelineContext *ctx, int32_t step);
bool pipeline_interleaved_schedule(PipelineContext *ctx);
bool pipeline_interleaved_step(PipelineContext *ctx, int32_t step,
                                int32_t virtual_stage);

bool pipeline_forward_stage(PipelineContext *ctx, int32_t stage_id,
                             int32_t micro_batch_id);
bool pipeline_backward_stage(PipelineContext *ctx, int32_t stage_id,
                              int32_t micro_batch_id);
bool pipeline_send_activation(PipelineContext *ctx, int32_t from_stage,
                               int32_t to_stage, float *data, int32_t size);
bool pipeline_recv_activation(PipelineContext *ctx, int32_t from_stage,
                               int32_t to_stage, float *data, int32_t size);
bool pipeline_send_gradients(PipelineContext *ctx, int32_t from_stage,
                              int32_t to_stage, float *data, int32_t size);
bool pipeline_recv_gradients(PipelineContext *ctx, int32_t from_stage,
                              int32_t to_stage, float *data, int32_t size);

float pipeline_calculate_bubble_overhead(int32_t num_stages,
                                          int32_t num_micro_batches);
float pipeline_calculate_memory_overhead(int32_t num_stages,
                                          int32_t num_micro_batches);

bool pipeline_checkpoint_activation(PipelineContext *ctx, int32_t stage_id,
                                     int32_t micro_batch_id);
bool pipeline_recompute_activation(PipelineContext *ctx, int32_t stage_id,
                                    int32_t micro_batch_id);
bool pipeline_should_recompute(PipelineContext *ctx, int32_t stage_id);

bool pipeline_flush(PipelineContext *ctx);
bool pipeline_optimizer_step(PipelineContext *ctx, float learning_rate);
bool pipeline_zero_grad(PipelineContext *ctx);

int32_t pipeline_get_comm_volume_per_step(const PipelineContext *ctx);

void pipeline_free(PipelineContext *ctx);

#endif
