#ifndef MINI_FSDP_ZERO_H
#define MINI_FSDP_ZERO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define FSDP_MAX_UNITS           256
#define FSDP_MAX_PARAMS          (128 * 1024 * 1024)
#define FSDP_PARAM_BUFFER_CAP    64
#define FSDP_DEFAULT_CHUNK_SIZE  (1024 * 1024)
#define FSDP_PREFETCH_DEPTH      3
#define FSDP_GRAD_REDUCE_BUF_CAP (128 * 1024 * 1024)

typedef enum {
    ZERO_STAGE_0 = 0,
    ZERO_STAGE_1 = 1,
    ZERO_STAGE_2 = 2,
    ZERO_STAGE_3 = 3,
    ZERO_STAGE_COUNT
} ZeROStage;

typedef enum {
    FSDP_PARAM_STATE_FREE     = 0,
    FSDP_PARAM_STATE_READY    = 1,
    FSDP_PARAM_STATE_FETCHING = 2,
    FSDP_PARAM_STATE_IN_USE   = 3,
    FSDP_PARAM_STATE_RELEASED = 4
} FsdpParamState;

typedef struct {
    float    *data;
    float    *grad;
    float    *momentum;   /* Adam m */
    float    *velocity;    /* Adam v */
    int32_t   num_elements;
    int32_t   param_id;
    FsdpParamState state;
    bool      requires_grad;
    bool      is_sharded;
} FsdpParameter;

typedef struct {
    int32_t   unit_id;
    int32_t   start_param_id;
    int32_t   end_param_id;
    int32_t   num_params;
    float    *flat_params;      /* Flattened contiguous buffer */
    float    *flat_grads;
    int32_t   flat_size;
    int32_t   device_id;
    bool      wrap_trainable;
    bool      flatten_parameters;
    bool      reshard_after_forward;
    bool      move_grads_to_cpu;
} FsdpUnit;

typedef struct {
    float    *data;
    float    *grad;
    float    *exp_avg;   /* m_t */
    float    *exp_avg_sq; /* v_t */
    int32_t   step;
    float     beta1;
    float     beta2;
    float     epsilon;
    float     weight_decay;
    int32_t   num_elements;
    int32_t   partition_start;
    int32_t   partition_end;
    bool      amsgrad;
} ZeROOptimizerState;

typedef struct {
    ZeROStage  stage;
    int32_t    world_size;
    int32_t    rank;
    int32_t    local_rank;
    int32_t    local_size;
    bool       overlap_comm_compute;
    bool       use_cpu_offload;
    bool       prefetch_params;
    int32_t    prefetch_depth;
    bool       sync_module_states;
    int32_t    param_fetch_buffer_size;
    int32_t    comm_bucket_size;
} FsdpConfig;

typedef struct {
    FsdpConfig          config;
    FsdpUnit            units[FSDP_MAX_UNITS];
    int32_t             num_units;
    FsdpParameter       params[FSDP_MAX_PARAMS];
    int32_t             num_params;
    ZeROOptimizerState  optimizer;
    float              *reduce_scatter_buffer;
    float              *all_gather_buffer;
    void               *comm_handle;
    int32_t             active_fetches;
    int32_t             prefetch_queue[FSDP_PREFETCH_DEPTH];
    int32_t             prefetch_head;
    int32_t             prefetch_tail;
    bool                initialized;
    int32_t             compute_stream_id;
    int32_t             comm_stream_id;
    bool                training;
} FsdpContext;

bool fsdp_init(FsdpContext *ctx, const FsdpConfig *config);
bool fsdp_wrap_module(FsdpContext *ctx, int32_t unit_id,
                       int32_t start_param, int32_t end_param,
                       bool flatten_params);

bool fsdp_reduce_scatter(FsdpContext *ctx, float *grad_buffer,
                          int32_t num_elements);
bool fsdp_all_gather(FsdpContext *ctx, float *param_buffer,
                      int32_t num_elements);
bool fsdp_fetch_parameter(FsdpContext *ctx, int32_t param_id);
bool fsdp_release_parameter(FsdpContext *ctx, int32_t param_id);
bool fsdp_prefetch_parameter(FsdpContext *ctx, int32_t param_id);

bool fsdp_forward(FsdpContext *ctx, int32_t unit_id,
                   const float *input, float *output, int32_t batch_size);
bool fsdp_backward(FsdpContext *ctx, int32_t unit_id,
                    const float *output_grad);

bool fsdp_optimizer_step_zero1(FsdpContext *ctx, float learning_rate);
bool fsdp_optimizer_step_zero2(FsdpContext *ctx, float learning_rate);
bool fsdp_optimizer_step_zero3(FsdpContext *ctx, float learning_rate);
bool fsdp_optimizer_step(FsdpContext *ctx, float learning_rate);

bool fsdp_sync_gradients_zero2(FsdpContext *ctx);
bool fsdp_update_parameters_zero2(FsdpContext *ctx);
bool fsdp_partition_optimizer_state_zero1(FsdpContext *ctx);

bool fsdp_zero_grad(FsdpContext *ctx);
bool fsdp_sync_module_states(FsdpContext *ctx);
bool fsdp_clip_grad_norm(FsdpContext *ctx, float max_norm);

float fsdp_get_comm_volume(const FsdpContext *ctx);
float fsdp_get_memory_savings(const FsdpContext *ctx);

bool fsdp_overlap_comm_compute_begin(FsdpContext *ctx);
bool fsdp_overlap_comm_compute_end(FsdpContext *ctx);

bool fsdp_checkpoint_save(const FsdpContext *ctx, const char *path);
bool fsdp_checkpoint_load(FsdpContext *ctx, const char *path);

void fsdp_free(FsdpContext *ctx);

#endif
