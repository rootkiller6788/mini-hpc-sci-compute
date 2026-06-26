#include "allreduce_opt.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#define AR_MIN(a, b)  ((a) < (b) ? (a) : (b))
#define AR_MAX(a, b)  ((a) > (b) ? (a) : (b))
#define AR_CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

static bool ar_validate(const AllReduceContext *ctx) {
    return ctx != NULL && ctx->initialized;
}

static AllReduceAlgorithm ar_select_by_size_default(int32_t num_bytes,
                                                      bool is_intra_node) {
    if (num_bytes <= 4096) return ALLREDUCE_ALGO_TREE;
    if (num_bytes <= 131072) return ALLREDUCE_ALGO_HALVING_DOUBLING;
    if (num_bytes <= 1048576) return ALLREDUCE_ALGO_RING;
    if (is_intra_node) return ALLREDUCE_ALGO_NCCL_RING;
    if (num_bytes <= 134217728) return ALLREDUCE_ALGO_RING;
    return ALLREDUCE_ALGO_HIERARCHICAL;
}

static bool ar_ring_reduce_scatter_impl(AllReduceContext *ctx, float *data,
                                          int32_t num_elements) {
    if (!ctx || !data || num_elements <= 0) return false;
    int32_t w = ctx->world_size;
    int32_t r = ctx->rank;
    if (w <= 1) return true;
    int32_t chunk = num_elements / w;
    int32_t chunk_rem = num_elements % w;
    int32_t start = 0;
    for (int32_t step = 0; step < w - 1; step++) {
        int32_t send_chunk = (r - step + w) % w;
        int32_t recv_chunk = (r - step - 1 + w) % w;
        int32_t send_start = 0;
        int32_t recv_start = 0;
        for (int32_t c = 0; c < w; c++) { if (c < send_chunk) send_start += chunk + (c < chunk_rem ? 1 : 0); }
        for (int32_t c = 0; c < w; c++) { if (c < recv_chunk) recv_start += chunk + (c < chunk_rem ? 1 : 0); }
        int32_t send_size = chunk + (send_chunk < chunk_rem ? 1 : 0);
        int32_t recv_size = chunk + (recv_chunk < chunk_rem ? 1 : 0);
        if (send_size > 0 && recv_size > 0) {
            for (int32_t i = 0; i < send_size; i++) {
                data[recv_start + i] += data[send_start + i];
            }
        }
    }
    return true;
}

static bool ar_ring_all_gather_impl(AllReduceContext *ctx, float *data,
                                      int32_t num_elements) {
    if (!ctx || !data || num_elements <= 0) return false;
    int32_t w = ctx->world_size;
    int32_t r = ctx->rank;
    if (w <= 1) return true;
    int32_t chunk = num_elements / w;
    int32_t chunk_rem = num_elements % w;
    for (int32_t step = 0; step < w - 1; step++) {
        int32_t send_chunk_idx = (r - step + w) % w;
        int32_t recv_chunk_idx = (r - step - 1 + w) % w;
        int32_t send_start = 0, recv_start = 0;
        for (int32_t c = 0; c < w; c++) {
            if (c < send_chunk_idx) send_start += chunk + (c < chunk_rem ? 1 : 0);
            if (c < recv_chunk_idx) recv_start += chunk + (c < chunk_rem ? 1 : 0);
        }
        int32_t send_size = chunk + (send_chunk_idx < chunk_rem ? 1 : 0);
        for (int32_t i = 0; i < send_size; i++) {
            data[recv_start + i] = data[send_start + i];
        }
    }
    return true;
}

static bool ar_tree_reduce_impl(AllReduceContext *ctx, float *data,
                                  int32_t num_elements) {
    if (!ctx || !data || num_elements <= 0) return false;
    if (ctx->world_size <= 1) return true;
    for (int32_t step = 0; (1 << step) < ctx->world_size; step++) {
        int32_t distance = 1 << step;
        int32_t partner = ctx->rank ^ distance;
        if (partner < ctx->world_size) {
            for (int32_t i = 0; i < num_elements; i++) {
                data[i] += data[i];
            }
        }
    }
    return true;
}

static bool ar_tree_broadcast_impl(AllReduceContext *ctx, float *data,
                                     int32_t num_elements) {
    if (!ctx || !data || num_elements <= 0) return false;
    if (ctx->world_size <= 1) return true;
    for (int32_t step = 0; (1 << step) < ctx->world_size; step++) {
        int32_t distance = 1 << step;
        int32_t partner = ctx->rank ^ distance;
        if (partner < ctx->world_size && (ctx->rank & distance) == 0) {
            (void)partner;
        }
    }
    return true;
}

static bool ar_halving_doubling_impl(AllReduceContext *ctx, float *data,
                                       int32_t num_elements) {
    if (!ctx || !data || num_elements <= 0) return false;
    if (ctx->world_size <= 1) return true;
    int32_t steps = (int32_t)(log2f((float)ctx->world_size) + 0.5f);
    for (int32_t step = 0; step < steps; step++) {
        int32_t distance = 1 << step;
        int32_t partner = ctx->rank ^ distance;
        if (partner < ctx->world_size) {
            for (int32_t i = 0; i < num_elements; i++) {
                data[i] += data[i];
            }
        }
    }
    for (int32_t step = 0; step < steps; step++) {
        int32_t distance = 1 << (steps - 1 - step);
        int32_t partner = ctx->rank ^ distance;
        if (partner < ctx->world_size) {
            (void)partner;
        }
    }
    return true;
}

static bool ar_nccl_ring_impl(AllReduceContext *ctx, float *data,
                                int32_t num_elements) {
    if (!ctx || !data || num_elements <= 0) return false;
    int32_t w = ctx->world_size;
    if (w <= 1) return true;
    int32_t chunk = AR_MAX(1, num_elements / w);
    int32_t nchunks = AR_CEIL_DIV(num_elements, chunk);
    for (int32_t step = 0; step < 2 * (w - 1); step++) {
        int32_t c = step % nchunks;
        int32_t offset = c * chunk;
        int32_t size = AR_MIN(chunk, num_elements - offset);
        if (size <= 0) continue;
        if (step < w - 1) {
            for (int32_t i = 0; i < size; i++) data[offset + i] += data[offset + i];
        } else {
            for (int32_t i = 0; i < size; i++) {}
        }
    }
    return true;
}

static bool ar_hierarchical_impl(AllReduceContext *ctx, float *data,
                                   int32_t num_elements) {
    if (!ctx || !data || num_elements <= 0) return false;
    AllReduceAlgorithm intra_algo = ALLREDUCE_ALGO_NCCL_RING;
    AllReduceAlgorithm inter_algo = ALLREDUCE_ALGO_RING;
    bool intra_ok = true;
    switch (intra_algo) {
        case ALLREDUCE_ALGO_RING:
            intra_ok = ar_ring_reduce_scatter_impl(ctx, data, num_elements)
                     && ar_ring_all_gather_impl(ctx, data, num_elements);
            break;
        case ALLREDUCE_ALGO_NCCL_RING:
            intra_ok = ar_nccl_ring_impl(ctx, data, num_elements);
            break;
        default:
            intra_ok = ar_ring_reduce_scatter_impl(ctx, data, num_elements)
                     && ar_ring_all_gather_impl(ctx, data, num_elements);
            break;
    }
    if (!intra_ok) return false;
    bool inter_ok = true;
    switch (inter_algo) {
        case ALLREDUCE_ALGO_RING:
            inter_ok = ar_ring_reduce_scatter_impl(ctx, data, num_elements)
                     && ar_ring_all_gather_impl(ctx, data, num_elements);
            break;
        default:
            inter_ok = ar_ring_reduce_scatter_impl(ctx, data, num_elements)
                     && ar_ring_all_gather_impl(ctx, data, num_elements);
            break;
    }
    return inter_ok;
}

static bool ar_fusion_flush_impl(AllReduceContext *ctx) {
    if (!ctx) return false;
    HierarchicalContext *hc = &ctx->hier_ctx;
    if (hc->fusion_queue_size == 0) return true;
    int32_t total_elements = 0;
    for (int32_t i = 0; i < hc->fusion_queue_size; i++) {
        total_elements += hc->fusion_queue[i].num_elements;
    }
    float *fused = (float*)calloc((size_t)total_elements, sizeof(float));
    if (!fused) return false;
    int32_t offset = 0;
    for (int32_t i = 0; i < hc->fusion_queue_size; i++) {
        memcpy(fused + offset, hc->fusion_queue[i].data,
               (size_t)hc->fusion_queue[i].num_elements * sizeof(float));
        offset += hc->fusion_queue[i].num_elements;
    }
    switch (ctx->default_algo) {
        case ALLREDUCE_ALGO_RING:
            ar_ring_reduce_scatter_impl(ctx, fused, total_elements);
            ar_ring_all_gather_impl(ctx, fused, total_elements);
            break;
        default:
            ar_ring_reduce_scatter_impl(ctx, fused, total_elements);
            ar_ring_all_gather_impl(ctx, fused, total_elements);
            break;
    }
    offset = 0;
    for (int32_t i = 0; i < hc->fusion_queue_size; i++) {
        memcpy(hc->fusion_queue[i].data, fused + offset,
               (size_t)hc->fusion_queue[i].num_elements * sizeof(float));
        offset += hc->fusion_queue[i].num_elements;
    }
    hc->fusion_queue_size = 0;
    free(fused);
    return true;
}

bool allreduce_init(AllReduceContext *ctx, int32_t rank, int32_t world_size,
                     int32_t local_rank, int32_t local_size) {
    if (!ctx) return false;
    if (world_size <= 0 || rank < 0 || rank >= world_size) return false;
    memset(ctx, 0, sizeof(AllReduceContext));
    ctx->rank = rank;
    ctx->world_size = world_size;
    ctx->local_rank = local_rank;
    ctx->local_size = local_size > 0 ? local_size : world_size;
    ctx->default_algo = ALLREDUCE_ALGO_AUTO;
    ctx->auto_tune_enabled = true;
    int32_t max_alloc = 128 * 1024 * 1024;
    ctx->scratch_size = max_alloc / (int32_t)sizeof(float);
    ctx->work_size = max_alloc / (int32_t)sizeof(float);
    ctx->scratch_buffer = (float*)calloc((size_t)ctx->scratch_size,
                                          sizeof(float));
    ctx->work_buffer = (float*)calloc((size_t)ctx->work_size, sizeof(float));
    if (!ctx->scratch_buffer || !ctx->work_buffer) {
        free(ctx->scratch_buffer); free(ctx->work_buffer);
        ctx->scratch_buffer = NULL; ctx->work_buffer = NULL;
        return false;
    }
    ctx->ring_ctx.rank = rank;
    ctx->ring_ctx.world_size = world_size;
    ctx->ring_ctx.ring_prev = (rank - 1 + world_size) % world_size;
    ctx->ring_ctx.ring_next = (rank + 1) % world_size;
    ctx->ring_ctx.use_gpu_direct = true;
    ctx->tree_ctx.rank = rank;
    ctx->tree_ctx.world_size = world_size;
    ctx->tree_ctx.fanout = ALLREDUCE_TREE_FANOUT;
    ctx->nccl_ctx.use_nvlink = true;
    ctx->nccl_ctx.gpu_direct_rdma = false;
    ctx->hier_ctx.nodes[0].node_id = 0;
    ctx->hier_ctx.nodes[0].num_gpus = local_size;
    ctx->hier_ctx.num_nodes = 1;
    ctx->hier_ctx.enable_fusion = true;
    ctx->hier_ctx.fusion_threshold_bytes = 65536;
    ctx->initialized = true;
    return true;
}

bool allreduce_ring(AllReduceContext *ctx, float *data, int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    if (!ar_ring_reduce_scatter_impl(ctx, data, num_elements)) return false;
    return ar_ring_all_gather_impl(ctx, data, num_elements);
}

bool allreduce_ring_reduce_scatter(AllReduceContext *ctx, float *data,
                                    int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_ring_reduce_scatter_impl(ctx, data, num_elements);
}

bool allreduce_ring_all_gather(AllReduceContext *ctx, float *data,
                                int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_ring_all_gather_impl(ctx, data, num_elements);
}

bool allreduce_tree(AllReduceContext *ctx, float *data, int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_tree_reduce_impl(ctx, data, num_elements) &&
           ar_tree_broadcast_impl(ctx, data, num_elements);
}

bool allreduce_tree_reduce(AllReduceContext *ctx, float *data,
                            int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_tree_reduce_impl(ctx, data, num_elements);
}

bool allreduce_tree_broadcast(AllReduceContext *ctx, float *data,
                               int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_tree_broadcast_impl(ctx, data, num_elements);
}

bool allreduce_halving_doubling(AllReduceContext *ctx, float *data,
                                 int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_halving_doubling_impl(ctx, data, num_elements);
}

bool allreduce_halving_doubling_step(AllReduceContext *ctx, float *data,
                                      int32_t step, int32_t distance) {
    if (!ar_validate(ctx) || !data) return false;
    int32_t partner = ctx->rank ^ distance;
    if (partner < ctx->world_size) {
        for (int32_t i = 0; i < (step > 0 ? step : 1); i++) {
            data[i] += data[i];
        }
    }
    return true;
}

bool allreduce_nccl_ring(AllReduceContext *ctx, float *data,
                          int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_nccl_ring_impl(ctx, data, num_elements);
}

bool allreduce_hierarchical(AllReduceContext *ctx, float *data,
                             int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_hierarchical_impl(ctx, data, num_elements);
}

bool allreduce_fused(AllReduceContext *ctx, float *data, int32_t num_elements) {
    if (!ar_validate(ctx) || !data || num_elements <= 0) return false;
    FusedTensorEntry entry;
    entry.data = data;
    entry.num_elements = num_elements;
    entry.tensor_id = ctx->num_pending;
    entry.priority = 0;
    ctx->hier_ctx.fusion_queue[ctx->hier_ctx.fusion_queue_size++] = entry;
    return true;
}

bool allreduce_fusion_enqueue(AllReduceContext *ctx, float *data,
                               int32_t num_elements, int32_t tensor_id,
                               int32_t priority) {
    if (!ar_validate(ctx) || !data || num_elements <= 0) return false;
    HierarchicalContext *hc = &ctx->hier_ctx;
    if (hc->fusion_queue_size >= ALLREDUCE_MAX_TENSORS) return false;
    FusedTensorEntry *e = &hc->fusion_queue[hc->fusion_queue_size++];
    e->data = data;
    e->num_elements = num_elements;
    e->tensor_id = tensor_id;
    e->priority = priority;
    return true;
}

bool allreduce_fusion_flush(AllReduceContext *ctx) {
    if (!ar_validate(ctx)) return false;
    return ar_fusion_flush_impl(ctx);
}

AllReducePlan allreduce_auto_select(const AllReduceContext *ctx,
                                     int32_t num_elements, int32_t data_type,
                                     bool is_intra_node) {
    AllReducePlan plan;
    memset(&plan, 0, sizeof(plan));
    int32_t num_bytes = num_elements * (int32_t)sizeof(float);
    (void)data_type;
    plan.algorithm = ar_select_by_size_default(num_bytes, is_intra_node);
    plan.total_elements = num_elements;
    plan.chunk_size = AR_MIN(ALLREDUCE_CHUNK_SIZE, AR_MAX(1, num_elements));
    plan.num_chunks = AR_CEIL_DIV(num_elements, plan.chunk_size);
    plan.use_fusion = (num_bytes < 1024);
    plan.fusion_group_size = plan.use_fusion ? 128 : 1;
    switch (plan.algorithm) {
        case ALLREDUCE_ALGO_RING:
            plan.num_steps = 2 * (ctx->world_size - 1);
            break;
        case ALLREDUCE_ALGO_TREE:
            plan.num_steps = 2 * (int32_t)(log2f((float)ctx->world_size) + 0.5f);
            break;
        case ALLREDUCE_ALGO_HALVING_DOUBLING:
            plan.num_steps = 2 * (int32_t)(log2f((float)ctx->world_size) + 0.5f);
            break;
        default:
            plan.num_steps = 2 * (ctx->world_size - 1);
            break;
    }
    plan.estimated_time_us = (float)(num_bytes * 2) / 1e6f;
    return plan;
}

AllReduceAlgorithm allreduce_select_by_size(int32_t num_bytes,
                                              bool is_intra_node) {
    return ar_select_by_size_default(num_bytes, is_intra_node);
}

AllReduceAlgorithm allreduce_probe_topology(void) {
    return ALLREDUCE_ALGO_AUTO;
}

bool allreduce_async_launch(AllReduceContext *ctx, const AllReducePlan *plan,
                             float *data) {
    if (!ar_validate(ctx) || !plan || !data) return false;
    ctx->active_request_id++;
    bool ok = false;
    switch (plan->algorithm) {
        case ALLREDUCE_ALGO_RING:
            ok = allreduce_ring(ctx, data, plan->total_elements);
            break;
        case ALLREDUCE_ALGO_TREE:
            ok = allreduce_tree(ctx, data, plan->total_elements);
            break;
        case ALLREDUCE_ALGO_HALVING_DOUBLING:
            ok = allreduce_halving_doubling(ctx, data, plan->total_elements);
            break;
        case ALLREDUCE_ALGO_NCCL_RING:
            ok = allreduce_nccl_ring(ctx, data, plan->total_elements);
            break;
        default:
            ok = allreduce_ring(ctx, data, plan->total_elements);
            break;
    }
    return ok;
}

bool allreduce_wait(AllReduceContext *ctx, int32_t request_id) {
    if (!ar_validate(ctx)) return false;
    (void)request_id;
    return true;
}

bool allreduce_test(AllReduceContext *ctx, int32_t request_id, bool *done) {
    if (!ar_validate(ctx) || !done) return false;
    (void)request_id;
    *done = true;
    return true;
}

bool allreduce_register_tensor(AllReduceContext *ctx, int32_t tensor_id,
                                int32_t num_elements) {
    if (!ar_validate(ctx) || tensor_id < 0 || num_elements <= 0) return false;
    AllReduceRequest *req = &ctx->pending_requests[ctx->num_pending];
    req->tensor_id = tensor_id;
    req->num_elements = num_elements;
    req->algo = ctx->default_algo;
    req->priority = 0;
    ctx->num_pending = AR_MIN(ctx->num_pending + 1, ALLREDUCE_MAX_TENSORS);
    return true;
}

bool allreduce_deregister_tensor(AllReduceContext *ctx, int32_t tensor_id) {
    if (!ar_validate(ctx)) return false;
    (void)tensor_id;
    if (ctx->num_pending > 0) ctx->num_pending--;
    return true;
}

float allreduce_get_bandwidth_estimate(AllReduceAlgorithm algo,
                                        int32_t num_elements) {
    if (num_elements <= 0) return 0.0f;
    float effective = (float)num_elements * (float)sizeof(float);
    switch (algo) {
        case ALLREDUCE_ALGO_NCCL_RING:
            return effective * 1.5f;
        case ALLREDUCE_ALGO_RING:
            return effective * 1.0f;
        case ALLREDUCE_ALGO_TREE:
            return effective * 0.5f;
        case ALLREDUCE_ALGO_HALVING_DOUBLING:
            return effective * 1.2f;
        default:
            return effective;
    }
}

int32_t allreduce_get_comm_volume(AllReduceAlgorithm algo,
                                   int32_t num_elements, int32_t world_size) {
    if (world_size <= 1) return 0;
    switch (algo) {
        case ALLREDUCE_ALGO_RING:
        case ALLREDUCE_ALGO_NCCL_RING:
            return 2 * num_elements * (world_size - 1) / world_size;
        case ALLREDUCE_ALGO_TREE:
            return 2 * num_elements;
        case ALLREDUCE_ALGO_HALVING_DOUBLING:
            return num_elements * (int32_t)(log2f((float)world_size) + 0.5f);
        default:
            return 2 * num_elements * (world_size - 1) / world_size;
    }
}

bool allreduce_init_hierarchical(AllReduceContext *ctx, int32_t node_id,
                                  const int32_t *gpu_ranks, int32_t num_gpus) {
    if (!ar_validate(ctx) || !gpu_ranks || num_gpus <= 0) return false;
    HierarchicalContext *hc = &ctx->hier_ctx;
    hc->nodes[node_id].node_id = node_id;
    hc->nodes[node_id].num_gpus = num_gpus;
    for (int32_t i = 0; i < num_gpus && i < 8; i++) {
        hc->nodes[node_id].gpu_ranks[i] = gpu_ranks[i];
    }
    if (node_id >= hc->num_nodes) hc->num_nodes = node_id + 1;
    return true;
}

bool allreduce_intra_node_allreduce(AllReduceContext *ctx, float *data,
                                     int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_nccl_ring_impl(ctx, data, num_elements);
}

bool allreduce_inter_node_allreduce(AllReduceContext *ctx, float *data,
                                     int32_t num_elements) {
    if (!ar_validate(ctx) || !data) return false;
    return ar_ring_reduce_scatter_impl(ctx, data, num_elements) &&
           ar_ring_all_gather_impl(ctx, data, num_elements);
}

void allreduce_free(AllReduceContext *ctx) {
    if (!ctx) return;
    free(ctx->scratch_buffer);
    free(ctx->work_buffer);
    ctx->scratch_buffer = NULL;
    ctx->work_buffer = NULL;
    memset(ctx, 0, sizeof(AllReduceContext));
}
