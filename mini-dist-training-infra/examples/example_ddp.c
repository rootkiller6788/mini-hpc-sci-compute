#include "ddp_data_parallel.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NUM_PARAMS      1024
#define BATCH_SIZE      32
#define INPUT_DIM       128
#define OUTPUT_DIM      64
#define NUM_EPOCHS      5
#define LEARNING_RATE   0.01f
#define WORLD_SIZE      4

static void generate_random_data(float *data, int32_t size) {
    for (int32_t i = 0; i < size; i++) {
        data[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }
}

static double compute_accuracy(const float *output, const float *target,
                                int32_t batch_size, int32_t output_dim) {
    int32_t correct = 0;
    for (int32_t b = 0; b < batch_size; b++) {
        int32_t pred_idx = 0;
        float max_val = output[b * output_dim];
        for (int32_t o = 1; o < output_dim; o++) {
            if (output[b * output_dim + o] > max_val) {
                max_val = output[b * output_dim + o];
                pred_idx = o;
            }
        }
        int32_t tgt_idx = 0;
        float tgt_max = target[b * output_dim];
        for (int32_t o = 1; o < output_dim; o++) {
            if (target[b * output_dim + o] > tgt_max) {
                tgt_max = target[b * output_dim + o];
                tgt_idx = o;
            }
        }
        if (pred_idx == tgt_idx) correct++;
    }
    return 100.0 * (double)correct / (double)batch_size;
}

int main(int argc, char *argv[]) {
    int32_t rank = 0;
    if (argc > 1) rank = atoi(argv[1]);

    printf("=== DDP Data Parallel Training Example ===\n");
    printf("Configuration: world_size=%d, params=%d, batch=%d\n",
           WORLD_SIZE, NUM_PARAMS, BATCH_SIZE);
    printf("Input: %d -> Hidden: %d nodes\n\n", INPUT_DIM, OUTPUT_DIM);

    DdpContext ctx;
    DdpConfig cfg = {0};
    cfg.rank = rank;
    cfg.world_size = WORLD_SIZE;
    cfg.is_master = (rank == 0);
    cfg.local_rank = rank % 2;
    cfg.local_size = 2;
    snprintf(cfg.master_addr, sizeof(cfg.master_addr), "127.0.0.1");
    cfg.master_port = 29500;
    snprintf(cfg.backend, sizeof(cfg.backend), "nccl");

    if (!ddp_init(&ctx, &cfg, NUM_PARAMS)) {
        fprintf(stderr, "[Rank %d] DDP init failed\n", rank);
        return 1;
    }
    printf("[Rank %d] DDP initialized successfully\n", rank);

    if (!ddp_broadcast_parameters(&ctx)) {
        fprintf(stderr, "[Rank %d] Parameter broadcast failed\n", rank);
        ddp_free(&ctx);
        return 1;
    }
    printf("[Rank %d] Parameters broadcast complete\n", rank);

    float *input  = (float*)calloc((size_t)(BATCH_SIZE * INPUT_DIM), sizeof(float));
    float *output = (float*)calloc((size_t)(BATCH_SIZE * OUTPUT_DIM), sizeof(float));
    float *target = (float*)calloc((size_t)(BATCH_SIZE * OUTPUT_DIM), sizeof(float));
    if (!input || !output || !target) {
        fprintf(stderr, "[Rank %d] Memory allocation failed\n", rank);
        ddp_free(&ctx);
        free(input); free(output); free(target);
        return 1;
    }

    float bubble = ddp_get_bubble_overhead(WORLD_SIZE);
    int32_t comm_vol = ddp_get_comm_volume(NUM_PARAMS, WORLD_SIZE);
    printf("[Rank %d] Estimated bubble overhead: %.2f%%\n", rank, bubble * 100.0f);
    printf("[Rank %d] Communication volume/step: %d elements\n", rank, comm_vol);

    for (int32_t epoch = 0; epoch < NUM_EPOCHS; epoch++) {
        generate_random_data(input, BATCH_SIZE * INPUT_DIM);
        generate_random_data(target, BATCH_SIZE * OUTPUT_DIM);

        ddp_zero_grad(&ctx);

        if (!ddp_forward(&ctx, input, output, BATCH_SIZE, INPUT_DIM, OUTPUT_DIM)) {
            fprintf(stderr, "[Rank %d] Forward pass failed at epoch %d\n", rank, epoch);
            break;
        }

        float *output_grad = (float*)calloc((size_t)(BATCH_SIZE * OUTPUT_DIM),
                                             sizeof(float));
        if (output_grad) {
            for (int32_t i = 0; i < BATCH_SIZE * OUTPUT_DIM; i++) {
                output_grad[i] = output[i] - target[i];
            }
            ddp_backward(&ctx, output_grad);
            free(output_grad);
        }

        int32_t request_id;
        if (!ddp_allreduce_gradients_async(&ctx, &request_id)) {
            fprintf(stderr, "[Rank %d] Async allreduce failed\n", rank);
            break;
        }

        if (!ddp_wait_allreduce(&ctx, request_id)) {
            fprintf(stderr, "[Rank %d] Wait allreduce failed\n", rank);
            break;
        }

        if (!ddp_optimizer_step(&ctx, LEARNING_RATE)) {
            fprintf(stderr, "[Rank %d] Optimizer step failed\n", rank);
            break;
        }

        double acc = compute_accuracy(output, target, BATCH_SIZE, OUTPUT_DIM);
        if (rank == 0) {
            printf("Epoch %d/%d | Accuracy: %.2f%%\n",
                   epoch + 1, NUM_EPOCHS, acc);
        }
    }

    printf("[Rank %d] Training complete. Total syncs: %d\n",
           rank, ctx.model.sync_counter);

    free(input); free(output); free(target);
    ddp_free(&ctx);
    printf("[Rank %d] Cleanup complete\n", rank);
    return 0;
}
