#include "checkpoint_strategy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECKPOINT_DATA_SIZE (1024 * 1024)

typedef struct {
    int     iteration;
    double  simulation_time;
    double  velocity[1000];
    double  pressure[1000];
    char    padding[8000];
} sim_state_t;

static void *sim_save_callback(void *ctx, uint32_t seq)
{
    sim_state_t *state = (sim_state_t *)ctx;
    static sim_state_t saved;
    memcpy(&saved, state, sizeof(sim_state_t));

    printf("  [save] Checkpoint %u: iter=%d sim_time=%.3f\n",
           seq, saved.iteration, saved.simulation_time);

    {
        char path[256];
        FILE *fp;
        snprintf(path, sizeof(path), "sim_state_%06u.bin", seq);
        fp = fopen(path, "wb");
        if (fp) {
            fwrite(&saved, sizeof(saved), 1, fp);
            fclose(fp);
        }
    }

    return (void *)(uintptr_t)seq;
}

static int sim_restore_callback(void *ctx, void *data, uint32_t seq)
{
    sim_state_t *state = (sim_state_t *)ctx;
    char path[256];
    FILE *fp;

    snprintf(path, sizeof(path), "sim_state_%06u.bin", seq);
    fp = fopen(path, "rb");
    if (!fp) return -1;

    fread(state, sizeof(sim_state_t), 1, fp);
    fclose(fp);

    printf("  [restore] Restored checkpoint %u: iter=%d\n",
           seq, state->iteration);
    (void)data;
    return 0;
}

static void simulate(sim_state_t *state, chkpt_manager_t *mgr,
                     int total_iterations)
{
    int i;
    double elapsed = 0.0;
    double timestep = 0.01;

    for (i = state->iteration; i < total_iterations; i++) {
        state->iteration = i;
        state->simulation_time += timestep;

        {
            int j;
            for (j = 0; j < 1000; j++) {
                state->velocity[j] = (double)((i * 13 + j * 7) % 1000) / 10.0;
                state->pressure[j] = (double)((i * 17 + j * 11) % 1000) / 5.0;
            }
        }

        elapsed += timestep;

        if (chkpt_mtbf_should_checkpoint(&mgr->mtbf, elapsed)) {
            printf("  MTBF trigger: checkpointing at iteration %d (elapsed=%.1fs)\n",
                   i, elapsed);
            chkpt_save(mgr);
        }

        usleep(5000);
    }
}

int main(void)
{
    sim_state_t state;
    chkpt_manager_t mgr;

    printf("=== Checkpoint Strategy Example ===\n\n");

    memset(&state, 0, sizeof(state));

    chkpt_init(&mgr, CHKPT_METHOD_APP);
    chkpt_set_restart_dir(&mgr, "./restart_example");
    chkpt_set_backup_dir(&mgr, "./backup_example");

    chkpt_set_app_callback(&mgr, sim_save_callback, sim_restore_callback,
                           &state);

    /* MTBF-aware strategy */
    printf("MTBF-aware checkpoint configuration:\n");
    printf("  MTBF = %.0f s (1 day)\n", mgr.mtbf.mtbf_seconds);
    printf("  Checkpoint write time = %.0f s\n", mgr.mtbf.checkpoint_time_sec);
    printf("  Optimal interval = %.0f s\n", mgr.mtbf.optimal_interval);
    printf("  Formula: sqrt(2 * C / M) = sqrt(2 * %.0f / %.0f) = %.0f\n",
           mgr.mtbf.checkpoint_time_sec, mgr.mtbf.mtbf_seconds,
           mgr.mtbf.optimal_interval);

    /* Multi-level checkpoint */
    chkpt_add_level(&mgr, CHKPT_LEVEL_SSD, "/local/ssd/checkpoints", 10, 5000.0);
    chkpt_add_level(&mgr, CHKPT_LEVEL_PFS, "/global/pfs/checkpoints", 5, 1000.0);
    chkpt_add_level(&mgr, CHKPT_LEVEL_BURST_BUFFER,
                    "/burst/buffer/checkpoints", 3, 10000.0);

    printf("Multi-level storage:\n");
    printf("  Level 0: SSD (local, 5000 MB/s, 10 files)\n");
    printf("  Level 1: PFS (parallel, 1000 MB/s, 5 files)\n");
    printf("  Level 2: Burst Buffer (10000 MB/s, 3 files)\n");

    /* SCR partner save and XOR */
    chkpt_scr_add_partner(&mgr, 1, "node01");
    chkpt_scr_add_partner(&mgr, 2, "node02");
    chkpt_scr_enable_xor(&mgr, 3);
    printf("SCR: 2 partners, XOR group size = %u\n", mgr.xor_group_size);

    /* DMTCP configuration */
    chkpt_set_dmtcp(&mgr, "coordinator:9999", "/global/chkpt/dmctp");
    printf("DMTCP: coordinator=%s, dir=%s\n",
           mgr.cr_coordinator, mgr.cr_checkpoint_dir);

    printf("\nStarting simulation with checkpoints...\n");
    simulate(&state, &mgr, 40);
    printf("Simulation complete. Final iteration: %d\n", state.iteration);

    printf("\n");
    chkpt_print_stats(&mgr);

    printf("\nRestoring from latest checkpoint...\n");
    memset(&state, 0, sizeof(state));
    chkpt_restore_latest(&mgr);

    chkpt_destroy(&mgr);

    {
        int i;
        for (i = 0; i <= 40; i++) {
            char path[256];
            snprintf(path, sizeof(path), "sim_state_%06u.bin", i);
            remove(path);
        }
    }

    printf("\nDone.\n");
    return 0;
}
