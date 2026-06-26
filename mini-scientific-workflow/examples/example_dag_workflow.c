#include "dag_workflow.h"
#include "container_singularity.h"
#include "provenance_repro.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int task_data_load(wf_task_t *task, void *user_data)
{
    (void)user_data;
    printf("  [%s] Loading data...\n", task->name);
    usleep(100000);
    return 0;
}

static int task_preprocess(wf_task_t *task, void *user_data)
{
    (void)user_data;
    printf("  [%s] Preprocessing...\n", task->name);
    usleep(200000);
    return 0;
}

static int task_simulate(wf_task_t *task, void *user_data)
{
    (void)user_data;
    printf("  [%s] Running simulation...\n", task->name);
    usleep(500000);
    return 0;
}

static int task_postprocess(wf_task_t *task, void *user_data)
{
    (void)user_data;
    printf("  [%s] Postprocessing results...\n", task->name);
    usleep(150000);
    return 0;
}

static int task_visualize(wf_task_t *task, void *user_data)
{
    (void)user_data;
    printf("  [%s] Generating visualizations...\n", task->name);
    usleep(200000);
    return 0;
}

static int task_fail_retry(wf_task_t *task, void *user_data)
{
    (void)user_data;
    if (task->retry_count < 2) {
        printf("  [%s] Simulated failure (retry %u)...\n",
               task->name, task->retry_count + 1);
        return -1;
    }
    printf("  [%s] Succeeded on retry %u!\n", task->name, task->retry_count);
    return 0;
}

int main(void)
{
    wf_dag_t dag;
    uint32_t t0, t1, t2, t3, t4, t5;

    printf("=== DAG Workflow Example ===\n\n");

    wf_dag_init(&dag);

    t0 = wf_task_add(&dag, "data_load", task_data_load, NULL);
    wf_task_set_resources(&dag, t0, 1, 2, WF_MEM_GB(4), WF_WALLTIME(600));
    wf_task_enable_checkpoint(&dag, t0);

    t1 = wf_task_add(&dag, "preprocess_a", task_preprocess, NULL);
    wf_task_set_resources(&dag, t1, 1, 4, WF_MEM_GB(8), WF_WALLTIME(1800));
    wf_task_add_dep(&dag, t1, t0);

    t2 = wf_task_add(&dag, "preprocess_b", task_preprocess, NULL);
    wf_task_set_resources(&dag, t2, 1, 4, WF_MEM_GB(8), WF_WALLTIME(1800));
    wf_task_add_dep(&dag, t2, t0);

    t3 = wf_task_add(&dag, "simulate", task_simulate, NULL);
    wf_task_set_resources(&dag, t3, 4, 32, WF_MEM_GB(64), WF_WALLTIME(3600));
    wf_task_add_dep(&dag, t3, t1);
    wf_task_add_dep(&dag, t3, t2);
    wf_task_set_retries(&dag, t3, 3);

    t4 = wf_task_add(&dag, "postprocess", task_postprocess, NULL);
    wf_task_set_resources(&dag, t4, 1, 4, WF_MEM_GB(4), WF_WALLTIME(600));
    wf_task_add_dep(&dag, t4, t3);

    t5 = wf_task_add(&dag, "visualize", task_visualize, NULL);
    wf_task_set_resources(&dag, t5, 1, 2, WF_MEM_GB(2), WF_WALLTIME(300));
    wf_task_add_dep(&dag, t5, t4);

    printf("Building DAG...\n");
    if (wf_dag_build(&dag) != 0) {
        fprintf(stderr, "Build failed\n");
        return 1;
    }

    wf_dag_print(&dag);
    printf("\n");

    printf("Executing single-threaded...\n");
    wf_dag_execute_single_thread(&dag);
    wf_dag_print_stats(&dag);
    printf("\n");

    {
        uint32_t rt = wf_task_add(&dag, "retry_test", task_fail_retry, NULL);
        wf_task_set_retries(&dag, rt, 5);
        wf_dag_build(&dag);
    }

    printf("Executing with 2 parallel workers...\n");
    wf_dag_execute(&dag, 2);
    wf_dag_print_stats(&dag);

    /* Container example */
    {
        sif_run_options_t opts;
        sif_recipe_t recipe;

        printf("\n--- Singularity Container Example ---\n");
        sif_init_run_options(&opts);
        sif_set_image(&opts, "my_simulation.sif");
        sif_enable_nvidia(&opts);
        sif_add_bind(&opts, "/home/data", "/data", false);
        sif_add_bind(&opts, "/home/output", "/output", false);
        snprintf(opts.command, sizeof(opts.command), "./simulation.sh");

        sif_recipe_init(&recipe);
        sif_recipe_set_bootstrap(&recipe, SIF_DEFBOOTSTRAP_DOCKER,
                                 "ubuntu:22.04", "22.04");
        sif_recipe_add_post(&recipe, "apt-get update && apt-get install -y gcc");
        sif_recipe_set_runscript(&recipe, "echo 'Starting simulation...'");
        sif_recipe_add_label(&recipe, "Author", "HPC Team");
        sif_recipe_add_label(&recipe, "Version", "1.0.0");
        sif_recipe_add_env(&recipe, "OMP_NUM_THREADS", "4");

        printf("Container definition ready.\n");
    }

    /* Provenance example */
    {
        prov_context_t ctx;
        prov_code_version_t code;
        uint32_t job_id;

        printf("\n--- Provenance Example ---\n");
        prov_init(&ctx, "scientific_workflow_demo");

        memset(&code, 0, sizeof(code));
        snprintf(code.repo_url, sizeof(code.repo_url),
                 "https://github.com/team/science-project");
        snprintf(code.branch, sizeof(code.branch), "main");
        snprintf(code.commit_hash, sizeof(code.commit_hash),
                 "abc123def456");
        snprintf(code.compiler, sizeof(code.compiler), "gcc");
        snprintf(code.compiler_flags, sizeof(code.compiler_flags),
                 "-O2 -std=c99");

        job_id = prov_job_begin(&ctx, "simulation_run");
        prov_job_add_param(&ctx, job_id, "timesteps", "10000", "int");
        prov_job_add_param(&ctx, job_id, "mesh_resolution", "256x256", "string");
        prov_job_add_param(&ctx, job_id, "CFL_number", "0.5", "float");
        prov_job_add_input(&ctx, job_id, "initial_conditions", "init.h5");
        prov_job_add_output(&ctx, job_id, "results", "results.h5");
        prov_job_set_code_version(&ctx, job_id, &code);
        prov_job_add_env(&ctx, job_id, "OMP_NUM_THREADS", "8");
        prov_job_add_dependency(&ctx, job_id, "hdf5", "1.14.0");
        prov_job_add_dependency(&ctx, job_id, "mpich", "4.1.0");
        prov_set_repro_level(&ctx, job_id, REPRO_EXACT);
        prov_job_end(&ctx, job_id);

        prov_job_print(&ctx->jobs[job_id], stdout);
        prov_manifest_write(&ctx, NULL);

        prov_destroy(&ctx);
    }

    wf_dag_destroy(&dag);
    printf("\nDone.\n");
    return 0;
}
