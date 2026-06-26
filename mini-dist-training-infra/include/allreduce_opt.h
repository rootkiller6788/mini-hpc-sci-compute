#ifndef MINI_ALLREDUCE_OPT_H
#define MINI_ALLREDUCE_OPT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define ALLREDUCE_MAX_TENSORS    512
#define ALLREDUCE_FUSION_BUF_SIZE (256 * 1024 * 1024)
#define ALLREDUCE_CHUNK_SIZE      (1 * 1024 * 1024)
#define ALLREDUCE_HIER_NODES_MAX  64
#define ALLREDUCE_TREE_FANOUT     4

typedef enum {
    ALLREDUCE_ALGO_RING               = 0,
    ALLREDUCE_ALGO_TREE               = 1,
    ALLREDUCE_ALGO_HALVING_DOUBLING   = 2,
    ALLREDUCE_ALGO_NCCL_RING          = 3,
    ALLREDUCE_ALGO_HIERARCHICAL       = 4,
    ALLREDUCE_ALGO_FUSED              = 5,
    ALLREDUCE_ALGO_AUTO               = 6,
    ALLREDUCE_ALGO_COUNT
} AllReduceAlgorithm;

typedef enum {
    ALLREDUCE_STAGE_REDUCE_SCATTER  = 0,
    ALLREDUCE_STAGE_ALL_GATHER      = 1,
    ALLREDUCE_STAGE_BROADCAST       = 2,
    ALLREDUCE_STAGE_DONE            = 3
} AllReduceStage;

typedef struct {
    float    *data;
    int32_t   num_elements;
    int32_t   tensor_id;
    AllReduceAlgorithm algo;
    int32_t   priority;
} AllReduceRequest;

typedef struct {
    AllReduceAlgorithm algorithm;
    int32_t   chunk_size;
    int32_t   num_chunks;
    int32_t   total_elements;
    int32_t   num_steps;
    float     estimated_time_us;
    bool      use_fusion;
    int32_t   fusion_group_size;
} AllReducePlan;

typedef struct {
    int32_t   rank;
    int32_t   world_size;
    int32_t   ring_prev;
    int32_t   ring_next;
    float    *send_chunk;
    float    *recv_chunk;
    int32_t   chunk_size;
    int32_t   num_chunks;
    bool      use_gpu_direct;
} RingAllReduceContext;

typedef struct {
    int32_t   rank;
    int32_t   world_size;
    int32_t   parent_rank;
    int32_t   children[ALLREDUCE_TREE_FANOUT];
    int32_t   num_children;
    float    *node_buffer;
    int32_t   fanout;
    bool      is_root;
    bool      is_leaf;
} TreeAllReduceContext;

typedef struct {
    int32_t   rank;
    int32_t   num_pairs;
    int32_t   partner_ranks[32];
    float    *send_buffer;
    float    *recv_buffer;
    int32_t   current_distance;
    int32_t   num_steps;
    bool      use_recursive_doubling;
} HalvingDoublingContext;

typedef struct {
    int32_t   peer_ranks[8];
    int32_t   num_peers;
    bool      use_nvlink;
    int32_t   nvlink_count;
    bool      use_pcie;
    int32_t   pcie_count;
    bool      use_ib;
    int32_t   ib_count;
    float    *gpu_buffer;
    int32_t   chunk_size;
    bool      gpu_direct_rdma;
} NcclRingContext;

typedef struct {
    int32_t   node_id;
    int32_t   num_gpus;
    int32_t   gpu_ranks[8];
    int32_t   inter_node_id;
    bool      is_intra_node;
    AllReduceAlgorithm intra_algo;
    AllReduceAlgorithm inter_algo;
} HierarchyNode;

typedef struct {
    float    *data;
    int32_t   num_elements;
    int32_t   tensor_id;
    int32_t   priority;
} FusedTensorEntry;

typedef struct {
    HierarchyNode      nodes[ALLREDUCE_HIER_NODES_MAX];
    int32_t            num_nodes;
    FusedTensorEntry   fusion_queue[ALLREDUCE_MAX_TENSORS];
    int32_t            fusion_queue_size;
    int32_t            fusion_buffer_size;
    float             *fusion_buffer;
    bool               enable_fusion;
    int32_t            fusion_threshold_bytes;
} HierarchicalContext;

typedef struct {
    int32_t               rank;
    int32_t               world_size;
    int32_t               local_rank;
    int32_t               local_size;
    AllReduceAlgorithm    default_algo;

    RingAllReduceContext      ring_ctx;
    TreeAllReduceContext      tree_ctx;
    HalvingDoublingContext    hd_ctx;
    NcclRingContext           nccl_ctx;
    HierarchicalContext       hier_ctx;

    float               *scratch_buffer;
    int32_t               scratch_size;
    float                *work_buffer;
    int32_t               work_size;

    AllReduceRequest     pending_requests[ALLREDUCE_MAX_TENSORS];
    int32_t               num_pending;
    int32_t               active_request_id;

    bool                  initialized;
    bool                  auto_tune_enabled;
} AllReduceContext;

bool allreduce_init(AllReduceContext *ctx, int32_t rank, int32_t world_size,
                     int32_t local_rank, int32_t local_size);

bool allreduce_ring(AllReduceContext *ctx, float *data, int32_t num_elements);
bool allreduce_ring_reduce_scatter(AllReduceContext *ctx, float *data,
                                    int32_t num_elements);
bool allreduce_ring_all_gather(AllReduceContext *ctx, float *data,
                                int32_t num_elements);

bool allreduce_tree(AllReduceContext *ctx, float *data, int32_t num_elements);
bool allreduce_tree_reduce(AllReduceContext *ctx, float *data,
                            int32_t num_elements);
bool allreduce_tree_broadcast(AllReduceContext *ctx, float *data,
                               int32_t num_elements);

bool allreduce_halving_doubling(AllReduceContext *ctx, float *data,
                                 int32_t num_elements);
bool allreduce_halving_doubling_step(AllReduceContext *ctx, float *data,
                                      int32_t step, int32_t distance);

bool allreduce_nccl_ring(AllReduceContext *ctx, float *data,
                          int32_t num_elements);

bool allreduce_hierarchical(AllReduceContext *ctx, float *data,
                             int32_t num_elements);

bool allreduce_fused(AllReduceContext *ctx, float *data, int32_t num_elements);
bool allreduce_fusion_enqueue(AllReduceContext *ctx, float *data,
                               int32_t num_elements, int32_t tensor_id,
                               int32_t priority);
bool allreduce_fusion_flush(AllReduceContext *ctx);

AllReducePlan allreduce_auto_select(const AllReduceContext *ctx,
                                     int32_t num_elements, int32_t data_type,
                                     bool is_intra_node);
AllReduceAlgorithm allreduce_select_by_size(int32_t num_bytes,
                                              bool is_intra_node);
AllReduceAlgorithm allreduce_probe_topology(void);

bool allreduce_async_launch(AllReduceContext *ctx, const AllReducePlan *plan,
                             float *data);
bool allreduce_wait(AllReduceContext *ctx, int32_t request_id);
bool allreduce_test(AllReduceContext *ctx, int32_t request_id, bool *done);

bool allreduce_register_tensor(AllReduceContext *ctx, int32_t tensor_id,
                                int32_t num_elements);
bool allreduce_deregister_tensor(AllReduceContext *ctx, int32_t tensor_id);

float allreduce_get_bandwidth_estimate(AllReduceAlgorithm algo,
                                        int32_t num_elements);
int32_t allreduce_get_comm_volume(AllReduceAlgorithm algo,
                                   int32_t num_elements, int32_t world_size);

bool allreduce_init_hierarchical(AllReduceContext *ctx, int32_t node_id,
                                  const int32_t *gpu_ranks, int32_t num_gpus);
bool allreduce_intra_node_allreduce(AllReduceContext *ctx, float *data,
                                     int32_t num_elements);
bool allreduce_inter_node_allreduce(AllReduceContext *ctx, float *data,
                                     int32_t num_elements);

void allreduce_free(AllReduceContext *ctx);

#endif
