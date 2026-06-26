#ifndef MINI_DDP_DATA_PARALLEL_H
#define MINI_DDP_DATA_PARALLEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define DDP_MAX_DEVICES          256
#define DDP_MAX_BUCKETS          64
#define DDP_DEFAULT_BUCKET_SIZE  (25 * 1024 * 1024)
#define DDP_RING_CHUNK_SIZE      (4 * 1024 * 1024)
#define DDP_ALLREDUCE_TIMEOUT_MS 30000
#define DDP_BARRIER_TIMEOUT_MS   60000
#define DDP_GRADIENT_BUCKET_CAP  128

typedef enum {
    DDP_ALGO_RING         = 0,
    DDP_ALGO_TREE         = 1,
    DDP_ALGO_ALLGATHER    = 2,
    DDP_ALGO_AUTO         = 3,
    DDP_ALGO_COUNT
} DdpAlgorithm;

typedef enum {
    DDP_COMM_STATE_IDLE        = 0,
    DDP_COMM_STATE_REDUCING    = 1,
    DDP_COMM_STATE_ALLGATHERING = 2,
    DDP_COMM_STATE_DONE        = 3
} DdpCommState;

typedef struct {
    int32_t device_id;
    int32_t rank;
    int32_t world_size;
    bool    is_master;
    char    master_addr[256];
    int32_t master_port;
    int32_t local_rank;
    int32_t local_size;
    char    backend[16];
} DdpConfig;

typedef struct {
    float    *gradients;
    int32_t   num_elements;
    int32_t   tensor_id;
    bool      ready;
    DdpCommState state;
    int32_t   allreduce_request_id;
} GradientBucket;

typedef struct {
    GradientBucket buckets[DDP_GRADIENT_BUCKET_CAP];
    int32_t   num_buckets;
    int32_t   pending_count;
    int32_t   completed_count;
    bool      allreduce_in_flight;
    int32_t   next_bucket_to_reduce;
} BucketManager;

typedef struct {
    float    *params;
    float    *grads;
    int32_t   num_params;
    bool      params_initialized;
    int32_t   sync_counter;
} DdpModel;

typedef struct {
    float     *send_buffer;
    float     *recv_buffer;
    int32_t    chunk_size;
    int32_t    ring_rank_next;
    int32_t    ring_rank_prev;
    int32_t    active_requests;
    DdpCommState state;
} RingCommState;

typedef struct {
    DdpConfig       config;
    DdpModel        model;
    BucketManager   bucket_mgr;
    RingCommState   ring_comm;
    bool            initialized;
    bool            overlap_comm_compute;
    int32_t         gradient_division_factor;
    int32_t         broadcast_root;
    DdpAlgorithm    algorithm;
} DdpContext;

bool ddp_init(DdpContext *ctx, const DdpConfig *config, int32_t num_params);
bool ddp_broadcast_parameters(DdpContext *ctx);
bool ddp_forward(DdpContext *ctx, const float *input, float *output,
                 int32_t batch_size, int32_t input_dim, int32_t output_dim);
bool ddp_backward(DdpContext *ctx, const float *output_grad);
bool ddp_allreduce_gradients(DdpContext *ctx);
bool ddp_allreduce_gradients_async(DdpContext *ctx, int32_t *request_id);
bool ddp_wait_allreduce(DdpContext *ctx, int32_t request_id);
bool ddp_optimizer_step(DdpContext *ctx, float learning_rate);
bool ddp_zero_grad(DdpContext *ctx);
bool ddp_sync_batch_norm(DdpContext *ctx);

bool ddp_bucket_gradients(DdpContext *ctx);
bool ddp_register_gradient_tensor(DdpContext *ctx, int32_t tensor_id,
                                   float *grad_data, int32_t num_elements);
bool ddp_finalize_buckets(DdpContext *ctx);
bool ddp_prepare_buckets_for_allreduce(DdpContext *ctx);

float ddp_get_bubble_overhead(int32_t world_size);
int32_t ddp_get_comm_volume(int32_t num_params, int32_t world_size);

void ddp_free(DdpContext *ctx);

#endif
