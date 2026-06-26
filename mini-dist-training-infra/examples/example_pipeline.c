#include "model_pipeline.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NUM_STAGES          4
#define NUM_MICRO_BATCHES   8
#define NUM_LAYERS          16
#define BATCH_SIZE          16
#define LEARNING_RATE       0.001f
#define STEPS_TO_RUN        20

static void print_schedule_info(const PipelineContext *ctx,
                                 PipelineSchedule schedule) {
    const char *schedule_names[] = {
        "GPipe", "1F1B", "Interleaved", "Chimera"
    };
    printf("  Schedule: %s\n", schedule_names[schedule]);
    printf("  Stages: %d, Micro-batches: %d, Layers: %d\n",
           ctx->config.num_stages, ctx->config.num_micro_batches,
           ctx->config.num_layers);
}

static void print_bubble_analysis(const PipelineContext *ctx) {
    printf("\n  Pipeline Bubble Analysis:\n");
    printf("  ----------------------------------------\n");
    float bubble = pipeline_calculate_bubble_overhead(
        ctx->config.num_stages, ctx->config.num_micro_batches);
    printf("  Bubble formula: (P-1)/(P+m-1) = (%.0f)/(%.0f+%.0f-1)\n",
           (float)(ctx->config.num_stages - 1),
           (float)ctx->config.num_stages,
           (float)ctx->config.num_micro_batches);
    printf("  Bubble overhead: %.2f%%\n", bubble * 100.0f);
    printf("  Steady state bubble: %.2f%%\n",
           ctx->bubble.steady_bubble_fraction * 100.0f);
    printf("  Warmup steps: %d, Steady steps: %d, Cooldown steps: %d\n",
           ctx->bubble.num_warmup_steps,
           ctx->bubble.num_steady_steps,
           ctx->bubble.num_cooldown_steps);
    printf("  Memory overhead factor: %.2fx\n",
           pipeline_calculate_memory_overhead(
               ctx->config.num_stages, ctx->config.num_micro_batches));
    printf("  Comm volume/step: %d\n",
           pipeline_get_comm_volume_per_step(ctx));
}

static int run_gpipe_demo(void) {
    printf("\n========== GPipe Schedule Demo ==========\n");
    PipelineContext ctx;
    PipelineConfig cfg = {0};
    cfg.schedule = PIPELINE_SCHEDULE_GPIPE;
    cfg.num_stages = NUM_STAGES;
    cfg.num_micro_batches = NUM_MICRO_BATCHES;
    cfg.num_layers = NUM_LAYERS;
    cfg.world_size = NUM_STAGES;
    cfg.checkpoint_mode = PIPELINE_CHECKPOINT_MODE_STAGE_BOUNDARY;
    cfg.enable_interleaved = false;
    cfg.overlap_comm = false;
    cfg.micro_batch_size = BATCH_SIZE;

    if (!pipeline_init(&ctx, &cfg)) {
        fprintf(stderr, "GPipe init failed\n");
        return 1;
    }
    print_schedule_info(&ctx, PIPELINE_SCHEDULE_GPIPE);
    print_bubble_analysis(&ctx);

    printf("\n  Running GPipe schedule (fill -> drain)...\n");
    int32_t step = 0;
    for (; step < STEPS_TO_RUN; step++) {
        if (!pipeline_gpipe_schedule(&ctx)) {
            fprintf(stderr, "GPipe schedule failed at step %d\n", step);
            break;
        }
        if (!pipeline_optimizer_step(&ctx, LEARNING_RATE)) break;
        if (!pipeline_zero_grad(&ctx)) break;
        pipeline_flush(&ctx);
    }
    printf("  GPipe demo: %d steps completed\n", step);
    pipeline_free(&ctx);
    return 0;
}

static int run_1f1b_demo(void) {
    printf("\n========== 1F1B Schedule Demo ==========\n");
    PipelineContext ctx;
    PipelineConfig cfg = {0};
    cfg.schedule = PIPELINE_SCHEDULE_1F1B;
    cfg.num_stages = NUM_STAGES;
    cfg.num_micro_batches = NUM_MICRO_BATCHES;
    cfg.num_layers = NUM_LAYERS;
    cfg.world_size = NUM_STAGES;
    cfg.checkpoint_mode = PIPELINE_CHECKPOINT_MODE_SELECTIVE;
    cfg.enable_interleaved = false;
    cfg.overlap_comm = false;
    cfg.micro_batch_size = BATCH_SIZE;

    if (!pipeline_init(&ctx, &cfg)) {
        fprintf(stderr, "1F1B init failed\n");
        return 1;
    }
    print_schedule_info(&ctx, PIPELINE_SCHEDULE_1F1B);
    print_bubble_analysis(&ctx);

    printf("\n  Running 1F1B per-step schedule...\n");
    for (int32_t step = 0; step < STEPS_TO_RUN; step++) {
        if (!pipeline_1f1b_step(&ctx, step)) {
            fprintf(stderr, "1F1B step %d failed\n", step);
            break;
        }
    }
    int32_t total_steps = ctx.config.num_stages +
                          ctx.config.num_micro_batches - 1;
    printf("  1F1B demo: total steps=%d, pipeline depth=%d\n",
           total_steps, ctx.config.num_stages);

    for (int32_t s = 0; s < ctx.config.num_stages; s++) {
        printf("  Stage %d: layers [%d..%d], %d layers, checkpoint=%s\n",
               s, ctx.stages[s].start_layer_id,
               ctx.stages[s].end_layer_id,
               ctx.stages[s].num_layers,
               ctx.stages[s].has_activation_checkpoint ? "yes" : "no");
    }
    pipeline_free(&ctx);
    return 0;
}

static int run_interleaved_demo(void) {
    printf("\n========== Interleaved Schedule Demo ==========\n");
    PipelineContext ctx;
    PipelineConfig cfg = {0};
    cfg.schedule = PIPELINE_SCHEDULE_INTERLEAVED;
    cfg.num_stages = NUM_STAGES / 2;
    cfg.num_micro_batches = NUM_MICRO_BATCHES;
    cfg.num_layers = NUM_LAYERS;
    cfg.world_size = NUM_STAGES;
    cfg.checkpoint_mode = PIPELINE_CHECKPOINT_MODE_STAGE_BOUNDARY;
    cfg.enable_interleaved = true;
    cfg.interleaved_chunks = 2;
    cfg.overlap_comm = false;
    cfg.micro_batch_size = BATCH_SIZE;

    if (!pipeline_init(&ctx, &cfg)) {
        fprintf(stderr, "Interleaved init failed\n");
        return 1;
    }
    print_schedule_info(&ctx, PIPELINE_SCHEDULE_INTERLEAVED);
    print_bubble_analysis(&ctx);

    printf("\n  Running interleaved schedule...\n");
    int32_t virtual_stages = ctx.config.num_stages * cfg.interleaved_chunks;
    printf("  Physical stages: %d, Virtual stages: %d\n",
           ctx.config.num_stages, virtual_stages);
    for (int32_t vs = 0; vs < virtual_stages; vs++) {
        for (int32_t step = 0; step < STEPS_TO_RUN; step++) {
            pipeline_interleaved_step(&ctx, step, vs);
        }
    }
    printf("  Interleaved demo complete (virtual stages=%d)\n", virtual_stages);
    pipeline_free(&ctx);
    return 0;
}

int main(void) {
    printf("=== Model/Pipeline Parallel Training Demo ===\n");
    printf("Configuration: stages=%d, micro_batches=%d, layers=%d\n\n",
           NUM_STAGES, NUM_MICRO_BATCHES, NUM_LAYERS);

    if (run_gpipe_demo() != 0) return 1;
    if (run_1f1b_demo() != 0) return 1;
    if (run_interleaved_demo() != 0) return 1;

    printf("\n=== All Pipeline Demos Complete ===\n");
    return 0;
}
