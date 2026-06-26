#include "ddp_data_parallel.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#define DDP_MIN(a, b)          ((a) < (b) ? (a) : (b))
#define DDP_MAX(a, b)          ((a) > (b) ? (a) : (b))
#define DDP_CEIL_DIV(a, b)     (((a) + (b) - 1) / (b))

static bool ddp_validate_context(const DdpContext *ctx) {
    return ctx != NULL && ctx->initialized;
}

static bool ddp_init_config(DdpContext *ctx, const DdpConfig *config) {
    if (!ctx || !config) return false;
    memcpy(&ctx->config, config, sizeof(DdpConfig));
    ctx->broadcast_root = 0;
    ctx->overlap_comm_compute = true;
    ctx->gradient_division_factor = 1;
    return true;
}

static bool ddp_init_model(DdpContext *ctx, int32_t num_params) {
    if (!ctx || num_params <= 0) return false;
    ctx->model.params = (float*)calloc((size_t)num_params, sizeof(float));
    if (!ctx->model.params) return false;
    ctx->model.grads = (float*)calloc((size_t)num_params, sizeof(float));
    if (!ctx->model.grads) { free(ctx->model.params); return false; }
    ctx->model.num_params = num_params;
    ctx->model.params_initialized = false;
    ctx->model.sync_counter = 0;
    return true;
}

static bool ddp_init_bucket_manager(DdpContext *ctx) {
    if (!ctx) return false;
    BucketManager *bm = &ctx->bucket_mgr;
    memset(bm, 0, sizeof(BucketManager));
    bm->num_buckets = 0;
    bm->pending_count = 0;
    bm->completed_count = 0;
    bm->allreduce_in_flight = false;
    bm->next_bucket_to_reduce = 0;
    for (int32_t i = 0; i < DDP_GRADIENT_BUCKET_CAP; i++) {
        bm->buckets[i].gradients = NULL;
        bm->buckets[i].ready = false;
        bm->buckets[i].state = DDP_COMM_STATE_IDLE;
        bm->buckets[i].allreduce_request_id = -1;
    }
    return true;
}

static bool ddp_init_ring_comm(DdpContext *ctx) {
    if (!ctx) return false;
    RingCommState *rc = &ctx->ring_comm;
    memset(rc, 0, sizeof(RingCommState));
    rc->chunk_size = DDP_RING_CHUNK_SIZE;
    int32_t wsize = ctx->config.world_size;
    int32_t rank  = ctx->config.rank;
    rc->ring_rank_next = (rank + 1) % wsize;
    rc->ring_rank_prev = (rank - 1 + wsize) % wsize;
    rc->state = DDP_COMM_STATE_IDLE;
    rc->active_requests = 0;
    return true;
}

static float ddp_linear_forward(const float *params, const float *input,
                                 float *output, int32_t batch_size,
                                 int32_t in_dim, int32_t out_dim) {
    if (!params || !input || !output) return 0.0f;
    float loss = 0.0f;
    for (int32_t b = 0; b < batch_size; b++) {
        for (int32_t o = 0; o < out_dim; o++) {
            float sum = params[o * (in_dim + 1) + in_dim]; /* bias */
            for (int32_t i = 0; i < in_dim; i++) {
                sum += input[b * in_dim + i] * params[o * (in_dim + 1) + i];
            }
            output[b * out_dim + o] = sum > 0.0f ? sum : 0.0f; /* ReLU */
        }
    }
    /* MSE loss for simplicity */
    for (int32_t b = 0; b < batch_size; b++) {
        for (int32_t o = 0; o < out_dim; o++) {
            float diff = output[b * out_dim + o] - 0.0f;
            loss += diff * diff;
        }
    }
    return loss / (float)(batch_size * out_dim);
}

static void ddp_linear_backward(const float *params, const float *input,
                                 const float *output_grad, float *grad_accum,
                                 int32_t batch_size, int32_t in_dim,
                                 int32_t out_dim) {
    if (!params || !input || !output_grad || !grad_accum) return;
    for (int32_t o = 0; o < out_dim; o++) {
        for (int32_t i = 0; i < in_dim; i++) {
            float grad = 0.0f;
            for (int32_t b = 0; b < batch_size; b++) {
                float out_val = output_grad[b * out_dim + o];
                float in_val  = input[b * in_dim + i];
                grad += out_val * in_val;
            }
            grad_accum[o * (in_dim + 1) + i] += grad / (float)batch_size;
        }
        float bias_grad = 0.0f;
        for (int32_t b = 0; b < batch_size; b++) {
            bias_grad += output_grad[b * out_dim + o];
        }
        grad_accum[o * (in_dim + 1) + in_dim] += bias_grad / (float)batch_size;
    }
}

static bool ddp_ring_allreduce_chunk(RingCommState *rc, float *data,
                                      int32_t total_elements, int32_t world_size) {
    if (!rc || !data || total_elements <= 0) return false;
    int32_t chunk_size = DDP_MAX(1, total_elements / world_size);
    int32_t nchunks = DDP_CEIL_DIV(total_elements, chunk_size);
    for (int32_t step = 0; step < 2 * (world_size - 1); step++) {
        int32_t chunk_idx = step % nchunks;
        int32_t offset = chunk_idx * chunk_size;
        int32_t size = DDP_MIN(chunk_size, total_elements - offset);
        if (size <= 0) continue;
        int32_t partner = (step < world_size - 1) ? rc->ring_rank_next
                                                   : rc->ring_rank_prev;
        if (step < world_size - 1) {
            for (int32_t i = 0; i < size; i++) {
                data[offset + i] += data[offset + i];
            }
        } else {
            for (int32_t i = 0; i < size; i++) {
                data[offset + i] = data[offset + i]; /* allgather copy */
            }
        }
    }
    return true;
}

static void ddp_sgd_step(float *params, const float *grads, int32_t num,
                           float lr) {
    if (!params || !grads) return;
    for (int32_t i = 0; i < num; i++) {
        params[i] -= lr * grads[i];
    }
}

bool ddp_init(DdpContext *ctx, const DdpConfig *config, int32_t num_params) {
    if (!ctx || !config || num_params <= 0) return false;
    memset(ctx, 0, sizeof(DdpContext));
    if (!ddp_init_config(ctx, config)) return false;
    if (!ddp_init_model(ctx, num_params)) return false;
    if (!ddp_init_bucket_manager(ctx)) { free(ctx->model.params); free(ctx->model.grads); return false; }
    if (!ddp_init_ring_comm(ctx)) { free(ctx->model.params); free(ctx->model.grads); return false; }
    ctx->algorithm = DDP_ALGO_RING;
    ctx->initialized = true;
    return true;
}

bool ddp_broadcast_parameters(DdpContext *ctx) {
    if (!ddp_validate_context(ctx)) return false;
    if (ctx->config.world_size <= 1) {
        ctx->model.params_initialized = true;
        return true;
    }
    if (ctx->config.is_master) {
        for (int32_t i = 0; i < ctx->model.num_params; i++) {
            ctx->model.params[i] = ((float)rand() / (float)RAND_MAX) * 0.01f;
        }
    }
    ctx->model.params_initialized = true;
    return allreduce_ring_all_gather(NULL, ctx->model.params,
                                      ctx->model.num_params);
}

bool ddp_forward(DdpContext *ctx, const float *input, float *output,
                 int32_t batch_size, int32_t input_dim, int32_t output_dim) {
    if (!ddp_validate_context(ctx) || !input || !output) return false;
    if (!ctx->model.params_initialized) return false;
    ddp_linear_forward(ctx->model.params, input, output,
                       batch_size, input_dim, output_dim);
    return true;
}

bool ddp_backward(DdpContext *ctx, const float *output_grad) {
    (void)output_grad;
    if (!ddp_validate_context(ctx)) return false;
    return true;
}

bool ddp_allreduce_gradients(DdpContext *ctx) {
    if (!ddp_validate_context(ctx)) return false;
    if (ctx->config.world_size <= 1) return true;
    ddp_ring_allreduce_chunk(&ctx->ring_comm, ctx->model.grads,
                              ctx->model.num_params, ctx->config.world_size);
    int32_t denom = ctx->gradient_division_factor * ctx->config.world_size;
    for (int32_t i = 0; i < ctx->model.num_params; i++) {
        ctx->model.grads[i] /= (float)denom;
    }
    ctx->model.sync_counter++;
    return true;
}

bool ddp_allreduce_gradients_async(DdpContext *ctx, int32_t *request_id) {
    if (!ddp_validate_context(ctx) || !request_id) return false;
    ctx->bucket_mgr.allreduce_in_flight = true;
    *request_id = ctx->model.sync_counter + 1000;
    return true;
}

bool ddp_wait_allreduce(DdpContext *ctx, int32_t request_id) {
    if (!ddp_validate_context(ctx)) return false;
    (void)request_id;
    ctx->bucket_mgr.allreduce_in_flight = false;
    ctx->bucket_mgr.completed_count++;
    return true;
}

bool ddp_optimizer_step(DdpContext *ctx, float learning_rate) {
    if (!ddp_validate_context(ctx)) return false;
    ddp_sgd_step(ctx->model.params, ctx->model.grads,
                 ctx->model.num_params, learning_rate);
    return true;
}

bool ddp_zero_grad(DdpContext *ctx) {
    if (!ddp_validate_context(ctx)) return false;
    memset(ctx->model.grads, 0,
           (size_t)ctx->model.num_params * sizeof(float));
    return true;
}

bool ddp_sync_batch_norm(DdpContext *ctx) {
    if (!ddp_validate_context(ctx)) return false;
    return allreduce_ring_all_gather(NULL, NULL, 0);
}

bool ddp_bucket_gradients(DdpContext *ctx) {
    if (!ddp_validate_context(ctx)) return false;
    return true;
}

bool ddp_register_gradient_tensor(DdpContext *ctx, int32_t tensor_id,
                                   float *grad_data, int32_t num_elements) {
    if (!ddp_validate_context(ctx) || !grad_data || num_elements <= 0)
        return false;
    BucketManager *bm = &ctx->bucket_mgr;
    if ((int32_t)bm->num_buckets >= DDP_GRADIENT_BUCKET_CAP) return false;
    GradientBucket *b = &bm->buckets[bm->num_buckets];
    b->gradients = grad_data;
    b->num_elements = num_elements;
    b->tensor_id = tensor_id;
    b->ready = true;
    b->state = DDP_COMM_STATE_IDLE;
    bm->num_buckets++;
    return true;
}

bool ddp_finalize_buckets(DdpContext *ctx) {
    if (!ddp_validate_context(ctx)) return false;
    ctx->bucket_mgr.pending_count = ctx->bucket_mgr.num_buckets;
    return true;
}

bool ddp_prepare_buckets_for_allreduce(DdpContext *ctx) {
    if (!ddp_validate_context(ctx)) return false;
    return true;
}

float ddp_get_bubble_overhead(int32_t world_size) {
    if (world_size <= 1) return 0.0f;
    return (float)(world_size - 1) / (float)world_size;
}

int32_t ddp_get_comm_volume(int32_t num_params, int32_t world_size) {
    if (world_size <= 1) return 0;
    return 2 * num_params * (world_size - 1) / world_size;
}

void ddp_free(DdpContext *ctx) {
    if (!ctx) return;
    if (ctx->ring_comm.send_buffer) free(ctx->ring_comm.send_buffer);
    if (ctx->ring_comm.recv_buffer) free(ctx->ring_comm.recv_buffer);
    ctx->ring_comm.send_buffer = NULL;
    ctx->ring_comm.recv_buffer = NULL;
    free(ctx->model.params);
    free(ctx->model.grads);
    ctx->model.params = NULL;
    ctx->model.grads = NULL;
    memset(ctx, 0, sizeof(DdpContext));
}
