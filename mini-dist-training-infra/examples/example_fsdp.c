#include "fsdp_zeRO.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NUM_PARAMS      256
#define PARAM_SIZE      128
#define WORLD_SIZE      4
#define BATCH_SIZE      8
#define NUM_STEPS       10
#define LEARNING_RATE   0.001f

static void init_random_params(FsdpContext *ctx) {
    for (int32_t i = 0; i < NUM_PARAMS; i++) {
        if (!fsdp_fetch_parameter(ctx, i)) continue;
        for (int32_t j = 0; j < PARAM_SIZE; j++) {
            ctx->params[i].data[j] =
                ((float)rand() / (float)RAND_MAX) * 0.02f - 0.01f;
        }
        fsdp_release_parameter(ctx, i);
    }
}

static void print_memory_breakdown(const FsdpContext *ctx) {
    float total_params_mb = 0.0f;
    float total_grads_mb = 0.0f;
    float total_opt_mb = 0.0f;
    for (int32_t i = 0; i < ctx->num_params; i++) {
        const FsdpParameter *p = &ctx->params[i];
        total_params_mb += (float)(p->num_elements * (int32_t)sizeof(float))
                           / (1024.0f * 1024.0f);
        total_grads_mb  += (float)(p->num_elements * (int32_t)sizeof(float))
                           / (1024.0f * 1024.0f);
        if (p->momentum && p->velocity) {
            total_opt_mb += (float)(2 * p->num_elements * (int32_t)sizeof(float))
                            / (1024.0f * 1024.0f);
        }
    }
    float savings = fsdp_get_memory_savings(ctx);
    printf("  Parameter memory: %.2f MB\n", total_params_mb);
    printf("  Gradient memory:  %.2f MB\n", total_grads_mb);
    printf("  Optimizer memory: %.2f MB (Adam M+V)\n", total_opt_mb);
    printf("  Total memory:     %.2f MB\n",
           total_params_mb + total_grads_mb + total_opt_mb);
    printf("  Memory savings:   %.0f%% (%s)\n", savings * 100.0f,
           savings > 0.5f ? "significant" : "moderate");
}

static int run_zero_stage_demo(ZeROStage stage, const char *name) {
    printf("\n========== %s Demo ==========\n", name);

    FsdpContext ctx;
    FsdpConfig cfg = {0};
    cfg.stage = stage;
    cfg.world_size = WORLD_SIZE;
    cfg.rank = 0;
    cfg.local_rank = 0;
    cfg.local_size = 2;
    cfg.overlap_comm_compute = true;
    cfg.use_cpu_offload = (stage == ZERO_STAGE_3);
    cfg.prefetch_params = (stage >= ZERO_STAGE_2);
    cfg.prefetch_depth = FSDP_PREFETCH_DEPTH;
    cfg.sync_module_states = true;
    cfg.comm_bucket_size = 25 * 1024 * 1024;

    if (!fsdp_init(&ctx, &cfg)) {
        fprintf(stderr, "%s init failed\n", name);
        return 1;
    }

    if (!fsdp_wrap_module(&ctx, 0, 0, NUM_PARAMS - 1, true)) {
        fprintf(stderr, "%s wrap module failed\n", name);
        fsdp_free(&ctx);
        return 1;
    }

    printf("  %s configuration:\n", name);
    printf("  - World size: %d, Stage: %s\n", WORLD_SIZE, name);
    printf("  - Overlap comm+compute: %s\n",
           cfg.overlap_comm_compute ? "enabled" : "disabled");
    printf("  - CPU offload: %s\n",
           cfg.use_cpu_offload ? "enabled" : "disabled");
    printf("  - Prefetch: %s (depth=%d)\n",
           cfg.prefetch_params ? "enabled" : "disabled",
           cfg.prefetch_depth);
    printf("  - Reshard after forward: %s\n",
           stage == ZERO_STAGE_3 ? "yes" : "no");
    float comm_vol = fsdp_get_comm_volume(&ctx);
    printf("  - Communication volume per step: %.2f MB\n",
           comm_vol / (1024.0f * 1024.0f));

    print_memory_breakdown(&ctx);

    printf("\n  Running %d training steps...\n", NUM_STEPS);

    float *input_buf  = (float*)calloc((size_t)BATCH_SIZE, sizeof(float));
    float *output_buf = (float*)calloc((size_t)BATCH_SIZE, sizeof(float));
    float *grad_buf   = (float*)calloc((size_t)BATCH_SIZE, sizeof(float));
    if (!input_buf || !output_buf || !grad_buf) {
        fprintf(stderr, "Buffer alloc failed\n");
        free(input_buf); free(output_buf); free(grad_buf);
        fsdp_free(&ctx);
        return 1;
    }

    for (int32_t s = 0; s < BATCH_SIZE; s++) {
        input_buf[s] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }

    float total_loss = 0.0f;
    for (int32_t step = 0; step < NUM_STEPS; step++) {
        fsdp_zero_grad(&ctx);

        if (stage == ZERO_STAGE_3) {
            for (int32_t p = 0; p < NUM_PARAMS; p++) {
                if (!fsdp_fetch_parameter(&ctx, p)) continue;
            }
        }

        if (!fsdp_forward(&ctx, 0, input_buf, output_buf, BATCH_SIZE)) {
            fprintf(stderr, "%s forward failed at step %d\n", name, step);
            break;
        }

        for (int32_t b = 0; b < BATCH_SIZE; b++) {
            grad_buf[b] = output_buf[b] - input_buf[b];
        }
        fsdp_backward(&ctx, 0, grad_buf);

        if (stage >= ZERO_STAGE_2) {
            fsdp_reduce_scatter(&ctx, NULL, 0);
            if (stage >= ZERO_STAGE_2) {
                fsdp_sync_gradients_zero2(&ctx);
            }
        }

        float grad_norm = 0.0f;
        for (int32_t i = 0; i < ctx.num_params; i++) {
            for (int32_t j = 0; j < ctx.params[i].num_elements; j++) {
                grad_norm += ctx.params[i].grad[j] *
                             ctx.params[i].grad[j];
            }
        }
        grad_norm = sqrtf(grad_norm);

        if (grad_norm > 1.0f) {
            fsdp_clip_grad_norm(&ctx, 1.0f);
        }

        if (!fsdp_optimizer_step(&ctx, LEARNING_RATE)) {
            fprintf(stderr, "%s optimizer step failed\n", name);
            break;
        }

        for (int32_t b = 0; b < BATCH_SIZE; b++) {
            total_loss += (output_buf[b] - input_buf[b]) *
                          (output_buf[b] - input_buf[b]);
        }
    }

    total_loss /= (float)(NUM_STEPS * BATCH_SIZE);
    printf("  Average loss: %.6f (steps=%d)\n", total_loss, NUM_STEPS);
    printf("  %s demo complete\n", name);

    free(input_buf); free(output_buf); free(grad_buf);
    fsdp_free(&ctx);
    return 0;
}

int main(void) {
    printf("=== FSDP / ZeRO Distributed Training Demo ===\n");
    printf("Configuration: params=%d, param_size=%d, world=%d\n\n",
           NUM_PARAMS, PARAM_SIZE, WORLD_SIZE);

    if (run_zero_stage_demo(ZERO_STAGE_0, "ZeRO-0 (Baseline)") != 0)
        return 1;
    if (run_zero_stage_demo(ZERO_STAGE_1, "ZeRO-1 (Optimizer State Partition)") != 0)
        return 1;
    if (run_zero_stage_demo(ZERO_STAGE_2, "ZeRO-2 (Gradient Partition)") != 0)
        return 1;
    if (run_zero_stage_demo(ZERO_STAGE_3, "ZeRO-3 (Parameter Partition)") != 0)
        return 1;

    printf("\n=== All ZeRO Stage Demos Complete ===\n");
    return 0;
}
