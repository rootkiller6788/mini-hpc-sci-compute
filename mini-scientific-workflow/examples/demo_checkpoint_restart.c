#include "checkpoint_strategy.h"
#include "hpc_io_hdf5.h"
#include "provenance_repro.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

/* ========================================================================
   Demo: Checkpoint/Restart with HDF5 output for a long-running simulation
   ======================================================================== */

#define N_PARTICLES      10000
#define N_PROPERTIES     8
#define N_TIMESTEPS      100
#define MAX_SEQUENCE     20

typedef struct {
    int    step;
    double time;
    double positions[N_PARTICLES * 3];
    double velocities[N_PARTICLES * 3];
    double properties[N_PARTICLES * N_PROPERTIES];
    double energy_total;
    double energy_kinetic;
    double energy_potential;
} particle_sim_t;

static void sim_init(particle_sim_t *sim)
{
    int i;
    memset(sim, 0, sizeof(*sim));
    for (i = 0; i < N_PARTICLES; i++) {
        sim->positions[i * 3 + 0] = rand_double() * 100.0;
        sim->positions[i * 3 + 1] = rand_double() * 100.0;
        sim->positions[i * 3 + 2] = rand_double() * 100.0;
        sim->velocities[i * 3 + 0] = (rand_double() - 0.5) * 2.0;
        sim->velocities[i * 3 + 1] = (rand_double() - 0.5) * 2.0;
        sim->velocities[i * 3 + 2] = (rand_double() - 0.5) * 2.0;
    }
    {
        int j;
        for (j = 0; j < N_PROPERTIES; j++) {
            for (i = 0; i < N_PARTICLES; i++) {
                sim->properties[i * N_PROPERTIES + j] = rand_double();
            }
        }
    }
}

static double rand_double(void)
{
    return (double)rand() / (double)RAND_MAX;
}

static void sim_compute_energy(particle_sim_t *sim)
{
    int i;
    double v2_sum = 0.0;

    for (i = 0; i < N_PARTICLES; i++) {
        double vx = sim->velocities[i * 3 + 0];
        double vy = sim->velocities[i * 3 + 1];
        double vz = sim->velocities[i * 3 + 2];
        v2_sum += vx * vx + vy * vy + vz * vz;
    }
    sim->energy_kinetic = 0.5 * v2_sum;
    sim->energy_potential = (double)N_PARTICLES * 0.1 * sim->time;
    sim->energy_total = sim->energy_kinetic + sim->energy_potential;
}

static void sim_step(particle_sim_t *sim, int step)
{
    int i;
    double dt = 0.01;

    sim->step = step;
    sim->time = (double)step * dt;

    for (i = 0; i < N_PARTICLES; i++) {
        sim->positions[i * 3 + 0] += sim->velocities[i * 3 + 0] * dt;
        sim->positions[i * 3 + 1] += sim->velocities[i * 3 + 1] * dt;
        sim->positions[i * 3 + 2] += sim->velocities[i * 3 + 2] * dt;

        sim->velocities[i * 3 + 0] += (rand_double() - 0.5) * 0.01;
        sim->velocities[i * 3 + 1] += (rand_double() - 0.5) * 0.01;
        sim->velocities[i * 3 + 2] += (rand_double() - 0.5) * 0.01;
    }

    sim_compute_energy(sim);
}

/* ---- Checkpoint save/restore callbacks for particle simulation ---- */

static void *particle_save(void *ctx, uint32_t seq)
{
    particle_sim_t *sim = (particle_sim_t *)ctx;
    char path[256];
    FILE *fp;

    snprintf(path, sizeof(path), "particle_chkpt_%06u.dat", seq);
    fp = fopen(path, "wb");
    if (!fp) return NULL;

    fwrite(sim, sizeof(particle_sim_t), 1, fp);
    fclose(fp);

    printf("  [ckpt] Saved step %d, energy=%.6f (seq %u, %.1f MB)\n",
           sim->step, sim->energy_total, seq,
           (double)sizeof(particle_sim_t) / 1048576.0);

    return (void *)(uintptr_t)seq;
}

static int particle_restore(void *ctx, void *data, uint32_t seq)
{
    particle_sim_t *sim = (particle_sim_t *)ctx;
    char path[256];
    FILE *fp;

    snprintf(path, sizeof(path), "particle_chkpt_%06u.dat", seq);
    fp = fopen(path, "rb");
    if (!fp) return -1;

    fread(sim, sizeof(particle_sim_t), 1, fp);
    fclose(fp);

    printf("  [restore] Restored step %d, energy=%.6f from seq %u\n",
           sim->step, sim->energy_total, seq);
    (void)data;
    return 0;
}

/* ---- HDF5 output writer ---- */

static void write_hdf5_output(particle_sim_t *sim, int step,
                              const char *fname)
{
    h5io_file_t h5;
    h5io_dataset_t ds_pos, ds_vel, ds_energy;

    h5io_open(&h5, fname, "w");

    h5io_create_group(&h5, "particle_data");
    h5io_open_group(&h5, "particle_data");

    h5io_dataset_init(&ds_pos);
    snprintf(ds_pos.name, sizeof(ds_pos.name), "positions");
    ds_pos.dtype = H5IO_DTYPE_FLOAT64;
    ds_pos.ndims = 2;
    ds_pos.dims[0] = N_PARTICLES;
    ds_pos.dims[1] = 3;
    ds_pos.chunked = true;
    ds_pos.chunk_dims[0] = 1024;
    ds_pos.chunk_dims[1] = 3;
    h5io_set_compression(&ds_pos, H5IO_COMPRESS_ZLIB, 4);
    h5io_set_shuffle(&ds_pos, true);
    h5io_create_dataset(&h5, &ds_pos);
    h5io_write_dataset(&h5, "positions", sim->positions);

    h5io_dataset_init(&ds_vel);
    snprintf(ds_vel.name, sizeof(ds_vel.name), "velocities");
    ds_vel.dtype = H5IO_DTYPE_FLOAT64;
    ds_vel.ndims = 2;
    ds_vel.dims[0] = N_PARTICLES;
    ds_vel.dims[1] = 3;
    h5io_set_compression(&ds_vel, H5IO_COMPRESS_ZLIB, 4);
    h5io_create_dataset(&h5, &ds_vel);
    h5io_write_dataset(&h5, "velocities", sim->velocities);

    h5io_dataset_init(&ds_energy);
    snprintf(ds_energy.name, sizeof(ds_energy.name), "energy");
    ds_energy.dtype = H5IO_DTYPE_FLOAT64;
    ds_energy.ndims = 1;
    ds_energy.dims[0] = 3;
    {
        double energy_arr[3] = {sim->energy_kinetic,
                                sim->energy_potential,
                                sim->energy_total};
        h5io_create_dataset(&h5, &ds_energy);
        h5io_write_dataset(&h5, "energy", energy_arr);
    }

    {
        h5io_attr_t attr;
        memset(&attr, 0, sizeof(attr));
        snprintf(attr.name, sizeof(attr.name), "step");
        attr.dtype = H5IO_DTYPE_INT32;
        attr.size = sizeof(int32_t);
        {
            int32_t val = (int32_t)step;
            attr.data = &val;
        }
        h5io_set_attr(&h5, "particle_data", &attr);
    }

    h5io_close(&h5);
    (void)step;
}

int main(void)
{
    particle_sim_t sim;
    chkpt_manager_t ckpt;
    prov_context_t prov;
    int step;
    uint32_t job_id, run_id;
    int crash_step = 45;
    bool use_crash = true;

    printf("=== Demo: Checkpoint/Restart with HDF5 Output ===\n\n");
    srand((unsigned int)time(NULL));

    /* ---- Initialize simulation ---- */
    sim_init(&sim);
    printf("Initialized: %d particles, %d properties, %.1f MB state\n",
           N_PARTICLES, N_PROPERTIES,
           (double)sizeof(sim) / 1048576.0);

    /* ---- Setup checkpoint manager ---- */
    chkpt_init(&ckpt, CHKPT_METHOD_APP);
    chkpt_set_app_callback(&ckpt, particle_save, particle_restore, &sim);
    chkpt_set_restart_dir(&ckpt, "./demo_cr_restart");
    chkpt_set_backup_dir(&ckpt, "./demo_cr_backup");

    chkpt_add_level(&ckpt, CHKPT_LEVEL_SSD, "/local/ssd", 8, 5000.0);
    chkpt_add_level(&ckpt, CHKPT_LEVEL_PFS, "/global/pfs", 3, 1000.0);
    chkpt_add_level(&ckpt, CHKPT_LEVEL_REMOTE, "/remote/object_store",
                    2, 500.0);

    chkpt_scr_add_partner(&ckpt, 1, "compute-01");
    chkpt_scr_add_partner(&ckpt, 2, "compute-02");
    chkpt_scr_enable_xor(&ckpt, 3);

    printf("Checkpoint levels: SSD(8 files) + PFS(3) + Remote(2)\n");
    printf("SCR: 2 partners, XOR group=%u\n", ckpt.xor_group_size);
    printf("MTBF optimal: %.0f s\n\n", ckpt.mtbf.optimal_interval);

    /* ---- Setup provenance ---- */
    prov_init(&prov, "particle_checkpoint_demo");
    prov_mlflow_create_experiment(&prov, "particle_sim_cr", "./mlruns");

    prov_mlflow_start_run(&prov, "particle_sim_cr",
                          "checkpoint_benchmark", &run_id);
    prov_mlflow_log_param(&prov, run_id, "n_particles",
                          "10000", "int");
    prov_mlflow_log_param(&prov, run_id, "n_timesteps",
                          "100", "int");
    prov_mlflow_log_param(&prov, run_id, "checkpoint_method",
                          "application_level", "string");

    job_id = prov_job_begin(&prov, "particle_simulation");
    prov_job_add_param(&prov, job_id, "n_particles",
                       "10000", "int");
    prov_job_add_param(&prov, job_id, "n_timesteps",
                       "100", "int");
    prov_job_add_param(&prov, job_id, "dt",
                       "0.01", "float");

    /* ---- Run simulation with periodic checkpointing ---- */
    printf("=== Running simulation (0-%d steps) with checkpoints ===\n",
           crash_step - 1);

    for (step = 0; step < crash_step; step++) {
        sim_step(&sim, step);

        if (step == 0 || step == 10 || step == 20 || step == 30 ||
            step == 40 || step == 44) {
            printf("Step %d: E_kin=%.4f E_pot=%.4f E_tot=%.4f\n",
                   step, sim.energy_kinetic, sim.energy_potential,
                   sim.energy_total);
        }

        if (step > 0 && step % 10 == 0) {
            chkpt_save(&ckpt);
            {
                char fname[128];
                snprintf(fname, sizeof(fname),
                         "particle_output_step_%04d.h5", step);
                write_hdf5_output(&sim, step, fname);
            }
        }

        if (step % 3 == 0) {
            prov_mlflow_log_metric(&prov, run_id, "energy_kinetic",
                                   sim.energy_kinetic, (uint32_t)step);
            prov_mlflow_log_metric(&prov, run_id, "energy_total",
                                   sim.energy_total, (uint32_t)step);
        }
    }

    printf("\n=== SIMULATED CRASH at step %d ===\n\n", crash_step);

    /* ---- Restore from last checkpoint ---- */
    {
        uint32_t restore_seq = ((uint32_t)(crash_step - 1) / 10) * 10;
        if (restore_seq == 0) {
            uint32_t s;
            for (s = 1; s < MAX_SEQUENCE; s++) {
                if (s * 10 < (uint32_t)crash_step)
                    restore_seq = s;
                else
                    break;
            }
            restore_seq *= 10;
        }

        printf("Restoring from checkpoint at step %u...\n",
               restore_seq > 0 ? restore_seq : 0);
        chkpt_restore(&ckpt, restore_seq > 0 ? restore_seq : 1);

        printf("Restarted at step %d\n\n", sim.step);
    }

    printf("=== Continuing simulation (%d-%d steps) ===\n",
           sim.step + 1, N_TIMESTEPS - 1);

    for (step = sim.step + 1; step < N_TIMESTEPS; step++) {
        sim_step(&sim, step);

        if (step % 20 == 0) {
            printf("Step %d: E_kin=%.4f E_pot=%.4f E_tot=%.4f\n",
                   step, sim.energy_kinetic, sim.energy_potential,
                   sim.energy_total);
        }

        if (step % 10 == 0) {
            chkpt_save(&ckpt);
        }

        prov_mlflow_log_metric(&prov, run_id, "energy_kinetic",
                               sim.energy_kinetic, (uint32_t)step);
    }

    /* ---- Final output ---- */
    write_hdf5_output(&sim, N_TIMESTEPS - 1,
                      "particle_output_final.h5");
    printf("\nFinal HDF5 output written.\n");

    prov_mlflow_log_metric(&prov, run_id, "final_energy",
                           sim.energy_total, N_TIMESTEPS);
    prov_mlflow_log_artifact(&prov, run_id,
                             "particle_output_final.h5");
    prov_mlflow_end_run(&prov, run_id);

    prov_job_add_input(&prov, job_id, "initial_config",
                       "particle_chkpt_000001.dat");
    prov_job_add_output(&prov, job_id, "final_state",
                        "particle_output_final.h5");
    prov_job_end(&prov, job_id);

    /* ---- Stats ---- */
    printf("\n=== Checkpoint Statistics ===\n");
    chkpt_print_stats(&ckpt);

    printf("\n=== Provenance Summary ===\n");
    prov_job_print(&prov->jobs[job_id], stdout);

    printf("\nMLflow Run: params=%u metrics=%u artifacts=%u\n",
           prov.runs[run_id].param_count,
           prov.runs[run_id].metric_count,
           prov.runs[run_id].artifact_count);

    /* ---- Cleanup ---- */
    chkpt_destroy(&ckpt);
    prov_destroy(&prov);

    {
        int i;
        for (i = 0; i <= N_TIMESTEPS; i++) {
            char path[256];
            snprintf(path, sizeof(path), "particle_chkpt_%06u.dat", i);
            remove(path);
            snprintf(path, sizeof(path), "particle_output_step_%04d.h5", i);
            remove(path);
        }
    }
    remove("particle_output_final.h5");
    (void)use_crash;

    printf("\n=== Demo Complete ===\n");
    return 0;
}
