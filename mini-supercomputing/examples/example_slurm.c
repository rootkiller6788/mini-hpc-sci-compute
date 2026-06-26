#include "slurm_scheduler.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

static void submit_sample_jobs(slurm_controller_t *ctrl);
static void demonstrate_backfill(slurm_controller_t *ctrl);
static void demonstrate_fairshare(slurm_controller_t *ctrl);
static void demonstrate_job_arrays(slurm_controller_t *ctrl);
static void demonstrate_dependencies(slurm_controller_t *ctrl);
static void demonstrate_gres(slurm_controller_t *ctrl);

int main(void)
{
    printf("\n");
    printf("  mini-supercomputing -- Slurm Scheduler Demo\n");
    printf("  =============================================\n\n");

    slurm_controller_t ctrl;
    slurm_init(&ctrl);

    printf("--- Create Partitions ---\n\n");
    slurm_add_partition(&ctrl, "gpu",        64,  4096,  32768, 720, SCHED_BACKFILL);
    slurm_add_partition(&ctrl, "cpu",       256, 16384, 131072, 1440, SCHED_BACKFILL);
    slurm_add_partition(&ctrl, "debug",       8,   512,   1024, 30,   SCHED_FIFO);
    slurm_add_partition(&ctrl, "interactive",  4,   256,    512, 120, SCHED_FIFO);
    slurm_add_partition(&ctrl, "highmem",    16,  1024,  65536, 1440, SCHED_FAIRSHARE);
    ctrl.preemption_enabled = true;
    ctrl.backfill_depth = 100;
    printf("  Created 5 partitions: gpu, cpu, debug, interactive, highmem\n\n");

    printf("--- Submit Sample Jobs ---\n\n");
    submit_sample_jobs(&ctrl);
    slurm_print_queue(&ctrl);

    printf("\n--- Scheduling Cycle 1 ---\n\n");
    slurm_schedule(&ctrl);
    slurm_print_queue(&ctrl);

    printf("\n--- Demonstrate Backfill ---\n\n");
    demonstrate_backfill(&ctrl);

    printf("\n--- Demonstrate Fairshare ---\n\n");
    demonstrate_fairshare(&ctrl);

    printf("\n--- Demonstrate Job Arrays ---\n\n");
    demonstrate_job_arrays(&ctrl);

    printf("\n--- Demonstrate Dependencies ---\n\n");
    demonstrate_dependencies(&ctrl);

    printf("\n--- Demonstrate GRES (GPU) ---\n\n");
    demonstrate_gres(&ctrl);

    printf("\n--- Simulate 50 Scheduling Cycles ---\n\n");
    slurm_simulate(&ctrl, 50);
    slurm_print_queue(&ctrl);

    printf("\n--- Job Accounting (sacct) ---\n\n");
    for (uint32_t id = 1001; id <= 1015; id++)
        slurm_sacct(&ctrl, id);

    printf("\n--- Fairshare Scores ---\n\n");
    const char *accounts[] = {"default", "physics", "chemistry", "bioinfo"};
    for (int a = 0; a < 4; a++) {
        double score = slurm_fairshare_score(&ctrl, accounts[a]);
        printf("  %-12s: %.4f\n", accounts[a], score);
    }

    printf("\n--- Job Hold & Release ---\n\n");
    slurm_job_t *held = slurm_job_create(&ctrl, "held_job", "debug", 1, 8, 1, 4096, 30);
    if (held) {
        held->priority = 300;
        slurm_job_submit(&ctrl, held);
        slurm_job_hold(&ctrl, held->job_id);
        printf("  Job #%u held (will not schedule)\n", held->job_id);
        slurm_schedule(&ctrl);
        slurm_job_release(&ctrl, held->job_id);
        printf("  Job #%u released\n", held->job_id);
    }

    printf("\n--- Preemption Demo ---\n\n");
    for (int i = 0; i < 3; i++) {
        char name[32];
        snprintf(name, sizeof(name), "low_prio_%d", i + 1);
        slurm_job_t *lp = slurm_job_create(&ctrl, name, "gpu", 8, 64, 1, 65536, 360);
        if (lp) { lp->priority = 50; slurm_job_submit(&ctrl, lp); }
    }
    slurm_job_t *hp = slurm_job_create(&ctrl, "high_prio", "gpu", 32, 256, 4, 262144, 480);
    if (hp) { hp->priority = 1000; slurm_job_submit(&ctrl, hp); }
    printf("  Submitted 3 low-priority + 1 high-priority jobs\n");
    slurm_preempt_jobs(&ctrl, 32);
    printf("  Preempted low-priority jobs to free nodes for high-priority\n");

    printf("\n--- Interactive srun Simulation ---\n\n");
    slurm_job_t *inter = slurm_job_create(&ctrl, "interactive_shell", "interactive",
                                           1, 2, 1, 4096, 60);
    if (inter) {
        inter->priority = 200;
        slurm_job_submit(&ctrl, inter);
        printf("  srun --pty --nodes=1 --ntasks=2 --time=60 /bin/bash\n");
        printf("  Interactive job #%u state: %s\n", inter->job_id,
               slurm_job_state_string(inter->state));
    }

    printf("\n--- Gang Scheduling Concept ---\n\n");
    slurm_job_t *gang1 = slurm_job_create(&ctrl, "gang_a", "gpu", 4, 16, 4, 32768, 60);
    slurm_job_t *gang2 = slurm_job_create(&ctrl, "gang_b", "gpu", 4, 16, 4, 32768, 60);
    if (gang1) { gang1->priority = 250; slurm_job_submit(&ctrl, gang1); }
    if (gang2) { gang2->priority = 250; slurm_job_submit(&ctrl, gang2); }
    printf("  Submitted 2 gang-scheduled jobs (must run simultaneously)\n");
    printf("  Gang jobs: #%u + #%u require coordinated scheduling\n",
           gang1 ? gang1->job_id : 0, gang2 ? gang2->job_id : 0);

    printf("\n  Slurm scheduler demo complete.\n\n");
    return 0;
}

static void submit_sample_jobs(slurm_controller_t *ctrl)
{
    slurm_job_t *j;
    j = slurm_job_create(ctrl, "train_gpt", "gpu", 32, 256, 8, 262144, 480);
    if (j) slurm_job_submit(ctrl, j);

    j = slurm_job_create(ctrl, "weather_sim", "cpu", 128, 1024, 2, 131072, 720);
    if (j) slurm_job_submit(ctrl, j);

    j = slurm_job_create(ctrl, "param_sweep", "cpu", 64, 512, 1, 65536, 240);
    if (j) slurm_job_submit(ctrl, j);

    j = slurm_job_create(ctrl, "debug_test", "debug", 1, 4, 1, 8192, 15);
    if (j) slurm_job_submit(ctrl, j);

    j = slurm_job_create(ctrl, "genome_seq", "highmem", 8, 128, 4, 524288, 1440);
    if (j) slurm_job_submit(ctrl, j);

    j = slurm_job_create(ctrl, "small_batch", "gpu", 1, 1, 8, 65536, 60);
    if (j) slurm_job_submit(ctrl, j);

    j = slurm_job_create(ctrl, "small_test", "gpu", 1, 1, 1, 16384, 30);
    if (j) slurm_job_submit(ctrl, j);

    j = slurm_job_create(ctrl, "interactive", "interactive", 1, 2, 1, 4096, 60);
    if (j) slurm_job_submit(ctrl, j);

    slurm_job_t *large = slurm_job_create(ctrl, "large_alloc", "gpu",
                                           48, 384, 8, 262144, 720);
    if (large) {
        large->priority = 500;
        slurm_job_submit(ctrl, large);
    }
}

static void demonstrate_backfill(slurm_controller_t *ctrl)
{
    printf("  Before backfill: pending=%u running=%u\n",
           ctrl->pending_count, ctrl->running_count);
    uint64_t launched = slurm_schedule_backfill(ctrl, 64);
    printf("  Backfill launched %lu jobs\n", (unsigned long)launched);
    slurm_print_queue(ctrl);
}

static void demonstrate_fairshare(slurm_controller_t *ctrl)
{
    for (uint32_t i = 0; i < ctrl->pending_count && i < 200; i++) {
        slurm_job_t *job = &ctrl->pending_queue[i];
        if (job->state != JOB_PENDING) continue;
        time_t wait = time(NULL) - job->submit_time;
        double boost = (double)wait / 3600.0;
        if (boost > 10.0) boost = 10.0;
        job->priority = (uint64_t)(100.0 + boost * 50.0);
    }
    slurm_schedule_fairshare(ctrl);
    printf("  Fairshare applied. Top pending jobs by priority:\n");
    for (uint32_t i = 0; i < ctrl->pending_count && i < 5; i++) {
        const slurm_job_t *j = &ctrl->pending_queue[i];
        printf("    #%u %-12s prio=%-4lu nodes=%-2lu time=%-4lum\n",
               j->job_id, j->job_name,
               (unsigned long)j->priority,
               (unsigned long)j->requested_nodes,
               (unsigned long)j->time_limit_minutes);
    }
}

static void demonstrate_job_arrays(slurm_controller_t *ctrl)
{
    slurm_job_array_t arr;
    memset(&arr, 0, sizeof(arr));
    arr.array_job_id = (uint32_t)(ctrl->next_job_id);
    arr.first_task_id = 1;
    arr.last_task_id = 20;
    arr.step = 1;
    arr.max_simultaneous = 5;
    arr.requested_nodes = 1;
    arr.requested_tasks = 1;
    arr.time_limit_minutes = 60;
    strcpy(arr.output_format, "array_%A_%a.out");
    strcpy(arr.error_format, "array_%A_%a.err");
    slurm_generate_job_array(ctrl, &arr);
    printf("  Generated job array #%u: tasks %u-%u (step=%u, max_simul=%u)\n",
           arr.array_job_id, arr.first_task_id, arr.last_task_id,
           arr.step, arr.max_simultaneous);
    printf("  Array queue now has %u pending jobs\n", ctrl->pending_count);
}

static void demonstrate_dependencies(slurm_controller_t *ctrl)
{
    slurm_job_t *j1 = slurm_job_create(ctrl, "preprocess", "cpu", 4, 32, 1, 32768, 120);
    if (j1) slurm_job_submit(ctrl, j1);
    uint32_t dep_id = j1 ? j1->job_id : 0;

    slurm_job_t *j2 = slurm_job_create(ctrl, "simulation", "cpu", 16, 128, 2, 65536, 360);
    if (j2) {
        slurm_set_job_dependency(j2, dep_id);
        slurm_job_submit(ctrl, j2);
    }

    slurm_job_t *j3 = slurm_job_create(ctrl, "postprocess", "cpu", 4, 16, 1, 16384, 60);
    if (j3) {
        slurm_set_job_dependency(j3, j2 ? j2->job_id : 0);
        slurm_job_submit(ctrl, j3);
    }

    printf("  Job dependency chain:\n");
    printf("    preprocess  (#%u)\n", dep_id);
    printf("      -> simulation  (#%u)\n", j2 ? j2->job_id : 0);
    printf("        -> postprocess (#%u)\n", j3 ? j3->job_id : 0);
}

static void demonstrate_gres(slurm_controller_t *ctrl)
{
    slurm_job_t *g1 = slurm_job_create(ctrl, "gpu_job_a", "gpu", 4, 32, 8, 131072, 240);
    if (g1) {
        slurm_add_gres(g1, "gpu", 4, HETERO_CUDA);
        slurm_job_submit(ctrl, g1);
    }

    slurm_job_t *g2 = slurm_job_create(ctrl, "gpu_job_b", "gpu", 8, 64, 8, 262144, 480);
    if (g2) {
        slurm_add_gres(g2, "gpu", 8, HETERO_CUDA);
        slurm_add_gres(g2, "nvswitch", 2, HETERO_NVSWITCH);
        slurm_job_submit(ctrl, g2);
    }

    slurm_job_t *g3 = slurm_job_create(ctrl, "fpga_job", "cpu", 1, 4, 1, 32768, 120);
    if (g3) {
        slurm_add_gres(g3, "fpga", 2, HETERO_FPGA);
        slurm_job_submit(ctrl, g3);
    }

    printf("  Submitted 3 jobs with GRES (GPU/FPGA) requests.\n");
    printf("  GRES summary:\n");
    printf("    #%u: gpu=4\n", g1 ? g1->job_id : 0);
    printf("    #%u: gpu=8 nvswitch=2\n", g2 ? g2->job_id : 0);
    printf("    #%u: fpga=2\n", g3 ? g3->job_id : 0);
}
