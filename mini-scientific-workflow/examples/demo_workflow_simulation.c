#include "dag_workflow.h"
#include "checkpoint_strategy.h"
#include "provenance_repro.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

#define SIM_GRID_X 128
#define SIM_GRID_Y 128
#define SIM_NSTEPS 50

/* ========================================================================
   Demo: Full scientific workflow simulation with checkpointing
   ======================================================================== */

typedef struct {
    char    name[64];
    double  grid[SIM_GRID_X * SIM_GRID_Y];
    double  grid_tmp[SIM_GRID_X * SIM_GRID_Y];
    int     current_step;
    int     total_steps;
    int     rank;
    int     world_size;
} sim_context_t;

static double rand_double(void)
{
    return (double)rand() / (double)RAND_MAX;
}

static void sim_grid_init(double *grid, int nx, int ny)
{
    int i, j;
    for (j = 0; j < ny; j++) {
        for (i = 0; i < nx; i++) {
            int idx = j * nx + i;
            double cx = (double)i / (double)nx - 0.5;
            double cy = (double)j / (double)ny - 0.5;
            grid[idx] = 300.0 + 50.0 * exp(-(cx * cx + cy * cy) * 20.0);
        }
    }
}

static void sim_apply_stencil(double *dst, const double *src,
                              int nx, int ny)
{
    int i, j;
    for (j = 1; j < ny - 1; j++) {
        for (i = 1; i < nx - 1; i++) {
            int c = j * nx + i;
            int n = (j - 1) * nx + i;
            int s = (j + 1) * nx + i;
            int w = j * nx + (i - 1);
            int e = j * nx + (i + 1);
            dst[c] = 0.25 * (src[n] + src[s] + src[w] + src[e]);
        }
    }
    for (j = 0; j < ny; j++) {
        dst[j * nx] = dst[j * nx + 1];
        dst[j * nx + nx - 1] = dst[j * nx + nx - 2];
    }
    for (i = 0; i < nx; i++) {
        dst[i] = dst[nx + i];
        dst[(ny - 1) * nx + i] = dst[(ny - 2) * nx + i];
    }
}

static int task_initialize(wf_task_t *task, void *user_data)
{
    sim_context_t *sim = (sim_context_t *)user_data;
    printf("[Sim %s] Initialize grid %dx%d\n",
           sim->name, SIM_GRID_X, SIM_GRID_Y);
    sim_grid_init(sim->grid, SIM_GRID_X, SIM_GRID_Y);
    sim->current_step = 0;
    task->cached_result = sim;
    task->cached_size = sizeof(sim_context_t);
    usleep(50000);
    return 0;
}

static int task_run_simulation(wf_task_t *task, void *user_data)
{
    sim_context_t *sim = (sim_context_t *)user_data;
    int step;

    printf("[Sim %s] Starting %d timesteps\n", sim->name, sim->total_steps);

    for (step = 0; step < sim->total_steps; step++) {
        sim_apply_stencil(sim->grid_tmp, sim->grid, SIM_GRID_X, SIM_GRID_Y);
        {
            int bufsize = SIM_GRID_X * SIM_GRID_Y;
            double *tmp = sim->grid;
            sim->grid = sim->grid_tmp;
            sim->grid_tmp = tmp;
        }
        sim->current_step = step + 1;
        usleep(20000);
    }

    printf("[Sim %s] Done: %d steps\n", sim->name, sim->current_step);
    task->cached_result = sim;
    task->cached_size = sizeof(sim_context_t);
    return 0;
}

static int task_analyze_results(wf_task_t *task, void *user_data)
{
    sim_context_t *sim = (sim_context_t *)user_data;
    double max_val = sim->grid[0];
    double min_val = sim->grid[0];
    double sum = 0.0;
    int i;
    int n = SIM_GRID_X * SIM_GRID_Y;

    for (i = 0; i < n; i++) {
        if (sim->grid[i] > max_val) max_val = sim->grid[i];
        if (sim->grid[i] < min_val) min_val = sim->grid[i];
        sum += sim->grid[i];
    }

    printf("[Sim %s] Analysis: min=%.3f max=%.3f mean=%.3f\n",
           sim->name, min_val, max_val, sum / (double)n);
    (void)task;
    return 0;
}

static int task_write_output(wf_task_t *task, void *user_data)
{
    sim_context_t *sim = (sim_context_t *)user_data;
    char fname[256];
    FILE *fp;

    snprintf(fname, sizeof(fname), "output_%s.dat", sim->name);
    fp = fopen(fname, "w");
    if (!fp) return -1;

    fprintf(fp, "# Simulation output: %s\n", sim->name);
    fprintf(fp, "# Steps: %d\n", sim->current_step);
    fprintf(fp, "# Grid: %dx%d\n", SIM_GRID_X, SIM_GRID_Y);
    {
        int j;
        for (j = 0; j < SIM_GRID_Y; j++) {
            int i;
            for (i = 0; i < SIM_GRID_X; i++) {
                fprintf(fp, "%.6f ", sim->grid[j * SIM_GRID_X + i]);
            }
            fprintf(fp, "\n");
        }
    }

    fclose(fp);
    printf("[Sim %s] Output written to %s\n", sim->name, fname);
    (void)task;
    return 0;
}

static void *checkpoint_save(void *ctx, uint32_t seq)
{
    wf_dag_t *dag = (wf_dag_t *)ctx;
    printf("[Checkpoint] Saving workflow state (seq %u)...\n", seq);
    {
        uint32_t i;
        for (i = 0; i < dag->task_count; i++) {
            if (dag->tasks[i].checkpoint_to_disk) {
                wf_dag_save_checkpoint(dag, i);
            }
        }
    }
    return (void *)(uintptr_t)seq;
}

static int checkpoint_restore(void *ctx, void *data, uint32_t seq)
{
    wf_dag_t *dag = (wf_dag_t *)ctx;
    printf("[Checkpoint] Restoring workflow state (seq %u)...\n", seq);
    {
        uint32_t i;
        for (i = 0; i < dag->task_count; i++) {
            wf_dag_load_checkpoint(dag, i);
        }
    }
    (void)data;
    return 0;
}

int main(void)
{
    wf_dag_t dag;
    chkpt_manager_t ckpt;
    prov_context_t prov;
    sim_context_t sim_A, sim_B;
    uint32_t t_init, t_simA, t_simB, t_analyze, t_output, t_meta;
    uint32_t job_id;

    printf("=== Demo: Full Scientific Workflow Simulation ===\n\n");
    srand(42);

    /* ---- Setup provenance ---- */
    prov_init(&prov, "workflow_simulation_demo");

    prov_mlflow_create_experiment(&prov, "heat_diffusion_sim",
                                  "./mlruns");

    {
        uint32_t run_id;
        prov_mlflow_start_run(&prov, "heat_diffusion_sim",
                              "run_2024_001", &run_id);
        prov_mlflow_log_param(&prov, run_id, "grid_size",
                              "128x128", "string");
        prov_mlflow_log_param(&prov, run_id, "num_steps",
                              "50", "int");
        prov_mlflow_log_param(&prov, run_id, "dt",
                              "0.001", "float");
        prov_mlflow_log_metric(&prov, run_id, "accuracy", 0.9876, 1);
        prov_mlflow_log_metric(&prov, run_id, "walltime", 12.5, 1);
        prov_mlflow_set_tag(&prov, run_id, "sim_type", "heat_diffusion");
        prov_mlflow_end_run(&prov, run_id);
    }

    /* ---- Setup workflows ---- */
    wf_dag_init(&dag);
    wf_dag_set_chkpt_dir(&dag, "./demo_checkpoints");

    /* Sim A context */
    memset(&sim_A, 0, sizeof(sim_A));
    snprintf(sim_A.name, sizeof(sim_A.name), "Region_North");
    sim_A.total_steps = SIM_NSTEPS;
    sim_A.rank = 0;
    sim_A.world_size = 4;

    /* Sim B context */
    memset(&sim_B, 0, sizeof(sim_B));
    snprintf(sim_B.name, sizeof(sim_B.name), "Region_South");
    sim_B.total_steps = SIM_NSTEPS / 2;
    sim_B.rank = 1;
    sim_B.world_size = 4;

    t_init = wf_task_add(&dag, "initialize", task_initialize, &sim_A);
    wf_task_set_resources(&dag, t_init, 1, 1, WF_MEM_MB(128), WF_WALLTIME(60));
    wf_task_enable_checkpoint(&dag, t_init);

    t_simA = wf_task_add(&dag, "sim_north", task_run_simulation, &sim_A);
    wf_task_set_resources(&dag, t_simA, 2, 16, WF_MEM_GB(8),
                          WF_WALLTIME(3600));
    wf_task_add_dep(&dag, t_simA, t_init);
    wf_task_set_retries(&dag, t_simA, 3);

    t_simB = wf_task_add(&dag, "sim_south", task_run_simulation, &sim_B);
    wf_task_set_resources(&dag, t_simB, 2, 16, WF_MEM_GB(8),
                          WF_WALLTIME(1800));
    wf_task_add_dep(&dag, t_simB, t_init);
    wf_task_set_retries(&dag, t_simB, 2);

    t_analyze = wf_task_add(&dag, "analyze", task_analyze_results, &sim_A);
    wf_task_set_resources(&dag, t_analyze, 1, 4, WF_MEM_GB(2),
                          WF_WALLTIME(300));
    wf_task_add_dep(&dag, t_analyze, t_simA);
    wf_task_add_dep(&dag, t_analyze, t_simB);

    t_output = wf_task_add(&dag, "output", task_write_output, &sim_A);
    wf_task_set_resources(&dag, t_output, 1, 1, WF_MEM_MB(256),
                          WF_WALLTIME(120));
    wf_task_add_dep(&dag, t_output, t_analyze);

    t_meta = wf_task_add(&dag, "output_south", task_write_output, &sim_B);
    wf_task_set_resources(&dag, t_meta, 1, 1, WF_MEM_MB(128),
                          WF_WALLTIME(60));
    wf_task_add_dep(&dag, t_meta, t_simB);

    /* ---- Setup checkpointing ---- */
    chkpt_init(&ckpt, CHKPT_METHOD_APP);
    chkpt_set_app_callback(&ckpt, checkpoint_save, checkpoint_restore, &dag);
    chkpt_set_restart_dir(&ckpt, "./demo_restart");
    chkpt_add_level(&ckpt, CHKPT_LEVEL_SSD, "/tmp/ckpt_ssd", 5, 4000.0);
    chkpt_add_level(&ckpt, CHKPT_LEVEL_PFS, "/global/ckpt_pfs", 3, 800.0);

    printf("MTBF config: MTBF=%.0fs, write=%.0fs → interval=%.0fs\n",
           ckpt.mtbf.mtbf_seconds, ckpt.mtbf.checkpoint_time_sec,
           ckpt.mtbf.optimal_interval);

    /* ---- Provenance: record job ---- */
    job_id = prov_job_begin(&prov, "workflow_execution");
    prov_job_add_param(&prov, job_id, "dag_tasks",
                       "6", "int");
    prov_job_add_param(&prov, job_id, "grid_resolution",
                       "128x128", "string");
    prov_job_add_param(&prov, job_id, "num_steps",
                       "50", "int");

    {
        prov_code_version_t code;
        memset(&code, 0, sizeof(code));
        snprintf(code.repo_url, sizeof(code.repo_url),
                 "https://github.com/science-team/mini-hpc");
        snprintf(code.branch, sizeof(code.branch), "main");
        snprintf(code.commit_hash, sizeof(code.commit_hash),
                 "4f3a2b1c9d8e7f6a5b4c3d2e1f0a9b8c");
        snprintf(code.compiler, sizeof(code.compiler), "gcc");
        snprintf(code.compiler_flags, sizeof(code.compiler_flags),
                 "-std=c99 -O2 -Wall");
        prov_job_set_code_version(&prov, job_id, &code);
    }

    prov_job_add_env(&prov, job_id, "OMP_NUM_THREADS", "8");
    prov_job_add_env(&prov, job_id, "OPENBLAS_NUM_THREADS", "8");
    prov_job_add_dependency(&prov, job_id, "hdf5", "1.14.0");
    prov_job_add_dependency(&prov, job_id, "mpich", "4.1.2");
    prov_job_add_dependency(&prov, job_id, "fftw", "3.3.10");

    /* ---- Execute ---- */
    printf("\n=== Building DAG ===\n");
    wf_dag_build(&dag);
    wf_dag_print(&dag);

    printf("\n=== Execute with 4 parallel workers ===\n");
    wf_dag_execute(&dag, 4);

    wf_dag_print_stats(&dag);

    /* ---- Save checkpoint after execution ---- */
    chkpt_save(&ckpt);

    printf("\n=== Checkpoint Statistics ===\n");
    chkpt_print_stats(&ckpt);

    /* ---- Provenance: finalize ---- */
    prov_job_add_output(&prov, job_id, "output_north",
                        "output_Region_North.dat");
    prov_job_add_output(&prov, job_id, "output_south",
                        "output_Region_South.dat");
    prov_job_end(&prov, job_id);

    printf("\n=== Provenance Manifest ===\n");
    prov_manifest_write(&prov, NULL);

    /* ---- Shared data reference counting demo ---- */
    prov_shared_register(&prov, "shared_grid", "output_Region_North.dat");
    prov_shared_ref_inc(&prov, "output_Region_North.dat");

    {
        uint32_t job2 = prov_job_begin(&prov, "downstream_analysis");
        prov_job_add_input(&prov, job2, "shared_data",
                           "output_Region_North.dat");
        prov_job_add_param(&prov, job2, "analysis_type",
                           "statistical", "string");
        prov_job_end(&prov, job2);
    }

    prov_shared_ref_dec(&prov, "output_Region_North.dat");
    printf("Reference count demo: shared data registered.\n");

    /* ---- Notebook provenance ---- */
    {
        uint32_t nb = (uint32_t)prov_notebook_register(
            &prov, "analysis_notebook.ipynb", "python3");
        prov_notebook_add_input(&prov, nb,
                                "output_Region_North.dat");
        prov_notebook_set_conda_env(&prov, nb,
                                    "./environment.yml");
        prov_notebook_set_docker_image(&prov, nb,
                                       "jupyter/scipy-notebook:latest");
        printf("Notebook provenance registered: %u inputs\n",
               prov.notebooks[nb].input_count);
    }

    /* ---- Cleanup ---- */
    wf_dag_destroy(&dag);
    chkpt_destroy(&ckpt);
    prov_destroy(&prov);

    remove("output_Region_North.dat");
    remove("output_Region_South.dat");

    printf("\n=== Demo Complete ===\n");
    return 0;
}
