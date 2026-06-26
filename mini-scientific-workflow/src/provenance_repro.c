#include "provenance_repro.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>

#ifdef _WIN32
#include <windows.h>
#define prov_stat _stat
#define prov_access _access
#define prov_mkdir(p) _mkdir(p)
typedef struct _stat prov_stat_t;
#else
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#define prov_stat stat
#define prov_access access
#define prov_mkdir(p) mkdir(p, 0755)
typedef struct stat prov_stat_t;
#endif

static const char *g_repro_names[] = {
    "none", "replicable", "exact"
};

static double prov_time_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int prov_init(prov_context_t *ctx, const char *project_name)
{
    if (!ctx || !project_name) return -1;
    memset(ctx, 0, sizeof(*ctx));
    snprintf(ctx->project_name, sizeof(ctx->project_name), "%s",
             project_name);
    snprintf(ctx->provenance_dir, sizeof(ctx->provenance_dir),
             ".prov_%s", project_name);
    ctx->track_env = true;
    prov_mkdir(ctx->provenance_dir);
    return 0;
}

void prov_destroy(prov_context_t *ctx)
{
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
}

uint32_t prov_job_begin(prov_context_t *ctx, const char *job_name)
{
    prov_job_t *job;
    if (!ctx || !job_name) return (uint32_t)-1;
    if (ctx->job_count >= PROV_MAX_DEPENDENCIES) return (uint32_t)-1;

    job = &ctx->jobs[ctx->job_count];
    memset(job, 0, sizeof(*job));
    snprintf(job->job_name, sizeof(job->job_name), "%s", job_name);
    snprintf(job->job_id, sizeof(job->job_id), "%s_%u",
             job_name, ctx->job_count);
    job->start_time = prov_time_now();
    job->ref_count = 1;
    job->repro_level = REPRO_REPLICABLE;

    return ctx->job_count++;
}

int prov_job_end(prov_context_t *ctx, uint32_t job_id)
{
    prov_job_t *job;
    if (!ctx || job_id >= ctx->job_count) return -1;
    job = &ctx->jobs[job_id];
    job->end_time = prov_time_now();
    job->walltime = job->end_time - job->start_time;
    return 0;
}

int prov_job_add_input(prov_context_t *ctx, uint32_t job_id,
                       const char *name, const char *path)
{
    prov_job_t *job;
    prov_artifact_t *art;
    prov_stat_t stbuf;

    if (!ctx || job_id >= ctx->job_count || !name || !path) return -1;
    job = &ctx->jobs[job_id];
    if (job->input_count >= PROV_MAX_INPUTS) return -1;

    art = &job->inputs[job->input_count];
    memset(art, 0, sizeof(*art));
    snprintf(art->name, sizeof(art->name), "%s", name);
    snprintf(art->path, sizeof(art->path), "%s", path);

    if (prov_stat(path, &stbuf) == 0) {
        art->size_bytes = (uint64_t)stbuf.st_size;
        art->timestamp = stbuf.st_mtime;
    }

    prov_compute_checksum(path, art->checksum, sizeof(art->checksum), "sha256");
    snprintf(art->checksum_algo, sizeof(art->checksum_algo), "sha256");

    snprintf(art->format, sizeof(art->format), "application/octet-stream");
    {
        const char *ext = strrchr(path, '.');
        if (ext) {
            if (strcmp(ext, ".h5") == 0 || strcmp(ext, ".hdf5") == 0)
                snprintf(art->format, sizeof(art->format), "application/x-hdf5");
            else if (strcmp(ext, ".nc") == 0)
                snprintf(art->format, sizeof(art->format), "application/x-netcdf");
            else if (strcmp(ext, ".csv") == 0)
                snprintf(art->format, sizeof(art->format), "text/csv");
            else if (strcmp(ext, ".json") == 0)
                snprintf(art->format, sizeof(art->format), "application/json");
        }
    }

    job->input_count++;
    return 0;
}

int prov_job_add_output(prov_context_t *ctx, uint32_t job_id,
                        const char *name, const char *path)
{
    prov_job_t *job;
    prov_artifact_t *art;

    if (!ctx || job_id >= ctx->job_count || !name || !path) return -1;
    job = &ctx->jobs[job_id];
    if (job->output_count >= PROV_MAX_OUTPUTS) return -1;

    art = &job->outputs[job->output_count];
    memset(art, 0, sizeof(*art));
    snprintf(art->name, sizeof(art->name), "%s", name);
    snprintf(art->path, sizeof(art->path), "%s", path);
    art->timestamp = time(NULL);

    snprintf(art->format, sizeof(art->format), "application/octet-stream");

    job->output_count++;
    return 0;
}

int prov_job_add_param(prov_context_t *ctx, uint32_t job_id,
                       const char *key, const char *value,
                       const char *type)
{
    prov_job_t *job;
    prov_param_t *p;

    if (!ctx || job_id >= ctx->job_count || !key || !value) return -1;
    job = &ctx->jobs[job_id];
    if (job->param_count >= PROV_MAX_PARAMS) return -1;

    p = &job->params[job->param_count];
    snprintf(p->key, sizeof(p->key), "%s", key);
    snprintf(p->value, sizeof(p->value), "%s", value);
    snprintf(p->type, sizeof(p->type), "%s", type ? type : "string");
    p->description[0] = '\0';

    job->param_count++;
    return 0;
}

int prov_job_set_code_version(prov_context_t *ctx, uint32_t job_id,
                              const prov_code_version_t *code)
{
    prov_job_t *job;
    if (!ctx || job_id >= ctx->job_count || !code) return -1;
    job = &ctx->jobs[job_id];
    job->code = *code;
    return 0;
}

int prov_job_add_env(prov_context_t *ctx, uint32_t job_id,
                     const char *key, const char *value)
{
    prov_job_t *job;
    if (!ctx || job_id >= ctx->job_count || !key || !value) return -1;
    job = &ctx->jobs[job_id];
    if (job->env_count >= PROV_MAX_ENVVARS) return -1;
    snprintf(job->env[job->env_count].key,
             sizeof(job->env[0].key), "%s", key);
    snprintf(job->env[job->env_count].value,
             sizeof(job->env[0].value), "%s", value);
    job->env_count++;
    return 0;
}

int prov_job_add_dependency(prov_context_t *ctx, uint32_t job_id,
                            const char *name, const char *version)
{
    prov_job_t *job;
    if (!ctx || job_id >= ctx->job_count || !name || !version) return -1;
    job = &ctx->jobs[job_id];
    if (job->dep_count >= PROV_MAX_DEPENDENCIES) return -1;
    snprintf(job->deps[job->dep_count].name,
             sizeof(job->deps[0].name), "%s", name);
    snprintf(job->deps[job->dep_count].version,
             sizeof(job->deps[0].version), "%s", version);
    job->dep_count++;
    return 0;
}

int prov_set_repro_level(prov_context_t *ctx, uint32_t job_id,
                         repro_level_t level)
{
    prov_job_t *job;
    if (!ctx || job_id >= ctx->job_count) return -1;
    job = &ctx->jobs[job_id];
    job->repro_level = level;
    return 0;
}

int prov_verify_reproducibility(prov_context_t *ctx, uint32_t job_id,
                                bool *exact, bool *replicable)
{
    prov_job_t *job;
    prov_stat_t st;

    if (!ctx || job_id >= ctx->job_count || !exact || !replicable) return -1;
    job = &ctx->jobs[job_id];

    *replicable = true;
    *exact = true;

    if (job->input_count == 0 && job->param_count == 0) {
        *replicable = false;
    }

    {
        uint32_t i;
        for (i = 0; i < job->output_count; i++) {
            if (prov_stat(job->outputs[i].path, &st) != 0) {
                *exact = false;
                *replicable = false;
                break;
            }
        }
    }

    if (!job->code.commit_hash[0]) {
        *exact = false;
    }

    return 0;
}

int prov_shared_register(prov_context_t *ctx, const char *name,
                         const char *path)
{
    prov_shared_data_t *s;
    if (!ctx || !name || !path) return -1;
    if (ctx->shared_count >= PROV_MAX_OUTPUTS) return -1;

    s = &ctx->shared[ctx->shared_count];
    memset(s, 0, sizeof(*s));
    snprintf(s->artifact.name, sizeof(s->artifact.name), "%s", name);
    snprintf(s->artifact.path, sizeof(s->artifact.path), "%s", path);
    s->ref_count = 1;
    s->can_delete = false;
    s->last_access = time(NULL);

    prov_compute_checksum(path, s->artifact.checksum,
                          sizeof(s->artifact.checksum), "sha256");

    ctx->shared_count++;
    return 0;
}

int prov_shared_ref_inc(prov_context_t *ctx, const char *path)
{
    uint32_t i;
    if (!ctx || !path) return -1;
    for (i = 0; i < ctx->shared_count; i++) {
        if (strcmp(ctx->shared[i].artifact.path, path) == 0) {
            ctx->shared[i].ref_count++;
            ctx->shared[i].last_access = time(NULL);
            return 0;
        }
    }
    return -1;
}

int prov_shared_ref_dec(prov_context_t *ctx, const char *path)
{
    uint32_t i;
    if (!ctx || !path) return -1;
    for (i = 0; i < ctx->shared_count; i++) {
        if (strcmp(ctx->shared[i].artifact.path, path) == 0) {
            if (ctx->shared[i].ref_count > 0)
                ctx->shared[i].ref_count--;
            ctx->shared[i].can_delete = (ctx->shared[i].ref_count == 0);
            return 0;
        }
    }
    return -1;
}

int prov_mlflow_create_experiment(prov_context_t *ctx,
                                  const char *name,
                                  const char *artifact_loc)
{
    prov_mlflow_experiment_t *exp;
    if (!ctx || !name) return -1;
    if (ctx->experiment_count >= 16) return -1;

    exp = &ctx->experiments[ctx->experiment_count];
    memset(exp, 0, sizeof(*exp));
    snprintf(exp->experiment_id, sizeof(exp->experiment_id), "exp_%u",
             ctx->experiment_count);
    snprintf(exp->experiment_name, sizeof(exp->experiment_name), "%s", name);
    if (artifact_loc) {
        snprintf(exp->artifact_location, sizeof(exp->artifact_location),
                 "%s", artifact_loc);
    }
    return (int)ctx->experiment_count++;
}

int prov_mlflow_start_run(prov_context_t *ctx,
                          const char *experiment_name,
                          const char *run_name,
                          uint32_t *run_id)
{
    prov_mlflow_run_t *run;
    uint32_t i;

    if (!ctx || !experiment_name || !run_id) return -1;
    if (ctx->run_count >= PROV_MAX_MLFLOW_RUNS) return -1;

    *run_id = ctx->run_count;
    run = &ctx->runs[ctx->run_count];
    memset(run, 0, sizeof(*run));
    snprintf(run->run_id, sizeof(run->run_id), "run_%u", ctx->run_count);
    snprintf(run->run_name, sizeof(run->run_name), "%s",
             run_name ? run_name : "unnamed");
    snprintf(run->lifecycle_stage, sizeof(run->lifecycle_stage), "active");
    run->start_time = prov_time_now();
    run->repro_level = REPRO_REPLICABLE;

    for (i = 0; i < ctx->experiment_count; i++) {
        if (strcmp(ctx->experiments[i].experiment_name, experiment_name) == 0) {
            snprintf(run->experiment_id, sizeof(run->experiment_id), "%s",
                     ctx->experiments[i].experiment_id);
            break;
        }
    }
    if (!run->experiment_id[0])
        snprintf(run->experiment_id, sizeof(run->experiment_id), "default");

    ctx->run_count++;
    return 0;
}

int prov_mlflow_end_run(prov_context_t *ctx, uint32_t run_id)
{
    prov_mlflow_run_t *run;
    if (!ctx || run_id >= ctx->run_count) return -1;
    run = &ctx->runs[run_id];
    run->end_time = prov_time_now();
    snprintf(run->lifecycle_stage, sizeof(run->lifecycle_stage), "finished");
    return 0;
}

int prov_mlflow_log_param(prov_context_t *ctx, uint32_t run_id,
                          const char *key, const char *value)
{
    prov_mlflow_run_t *run;
    if (!ctx || run_id >= ctx->run_count || !key || !value) return -1;
    run = &ctx->runs[run_id];
    if (run->param_count >= PROV_MAX_MLFLOW_PARAMS) return -1;
    snprintf(run->params[run->param_count].key,
             sizeof(run->params[0].key), "%s", key);
    snprintf(run->params[run->param_count].value,
             sizeof(run->params[0].value), "%s", value);
    snprintf(run->params[run->param_count].type,
             sizeof(run->params[0].type), "string");
    run->param_count++;
    return 0;
}

int prov_mlflow_log_metric(prov_context_t *ctx, uint32_t run_id,
                           const char *key, double value, uint32_t step)
{
    prov_mlflow_run_t *run;
    if (!ctx || run_id >= ctx->run_count || !key) return -1;
    run = &ctx->runs[run_id];
    if (run->metric_count >= PROV_MAX_MLFLOW_METRICS) return -1;
    snprintf(run->metrics[run->metric_count].key,
             sizeof(run->metrics[0].key), "%s", key);
    run->metrics[run->metric_count].value = value;
    run->metrics[run->metric_count].timestamp = prov_time_now();
    run->metrics[run->metric_count].step = step;
    run->metric_count++;
    return 0;
}

int prov_mlflow_log_artifact(prov_context_t *ctx, uint32_t run_id,
                             const char *path)
{
    prov_mlflow_run_t *run;
    prov_artifact_t *art;
    prov_stat_t st;

    if (!ctx || run_id >= ctx->run_count || !path) return -1;
    run = &ctx->runs[run_id];
    if (run->artifact_count >= PROV_MAX_OUTPUTS) return -1;

    art = &run->artifacts[run->artifact_count];
    memset(art, 0, sizeof(*art));
    snprintf(art->path, sizeof(art->path), "%s", path);

    {
        const char *basename = strrchr(path, '/');
        if (!basename) basename = strrchr(path, '\\');
        if (basename)
            snprintf(art->name, sizeof(art->name), "%s", basename + 1);
        else
            snprintf(art->name, sizeof(art->name), "%s", path);
    }

    if (prov_stat(path, &st) == 0) {
        art->size_bytes = (uint64_t)st.st_size;
        art->timestamp = st.st_mtime;
    }

    prov_compute_checksum(path, art->checksum, sizeof(art->checksum), "sha256");
    run->artifact_count++;
    return 0;
}

int prov_mlflow_set_tag(prov_context_t *ctx, uint32_t run_id,
                        const char *key, const char *value)
{
    prov_mlflow_run_t *run;
    if (!ctx || run_id >= ctx->run_count || !key || !value) return -1;
    run = &ctx->runs[run_id];
    if (run->tag_count >= PROV_MAX_MLFLOW_TAGS) return -1;
    snprintf(run->tags[run->tag_count].key,
             sizeof(run->tags[0].key), "%s", key);
    snprintf(run->tags[run->tag_count].value,
             sizeof(run->tags[0].value), "%s", value);
    run->tag_count++;
    return 0;
}

int prov_notebook_register(prov_context_t *ctx, const char *path,
                           const char *kernel_name)
{
    prov_notebook_t *nb;
    if (!ctx || !path) return -1;
    if (ctx->notebook_count >= 8) return -1;

    nb = &ctx->notebooks[ctx->notebook_count];
    memset(nb, 0, sizeof(*nb));
    snprintf(nb->notebook_path, sizeof(nb->notebook_path), "%s", path);
    if (kernel_name)
        snprintf(nb->kernel_name, sizeof(nb->kernel_name), "%s", kernel_name);
    snprintf(nb->python_version, sizeof(nb->python_version), "3.11");
    nb->execution_time = 0.0;

    return (int)ctx->notebook_count++;
}

int prov_notebook_add_input(prov_context_t *ctx, uint32_t nb_id,
                            const char *path)
{
    prov_notebook_t *nb;
    if (!ctx || nb_id >= ctx->notebook_count || !path) return -1;
    nb = &ctx->notebooks[nb_id];
    if (nb->input_count >= PROV_MAX_NOTEBOOK_INPUTS) return -1;
    snprintf(nb->inputs[nb->input_count], PROV_MAX_PATH, "%s", path);
    nb->input_count++;
    return 0;
}

int prov_notebook_set_conda_env(prov_context_t *ctx, uint32_t nb_id,
                                const char *env_path)
{
    prov_notebook_t *nb;
    if (!ctx || nb_id >= ctx->notebook_count || !env_path) return -1;
    nb = &ctx->notebooks[nb_id];
    snprintf(nb->conda_env_path, sizeof(nb->conda_env_path), "%s", env_path);
    return 0;
}

int prov_notebook_set_docker_image(prov_context_t *ctx, uint32_t nb_id,
                                   const char *image)
{
    prov_notebook_t *nb;
    if (!ctx || nb_id >= ctx->notebook_count || !image) return -1;
    nb = &ctx->notebooks[nb_id];
    snprintf(nb->docker_image, sizeof(nb->docker_image), "%s", image);
    return 0;
}

int prov_notebook_lock_dependencies(prov_context_t *ctx, uint32_t nb_id,
                                    const char *pip_req_path)
{
    prov_notebook_t *nb;
    if (!ctx || nb_id >= ctx->notebook_count || !pip_req_path) return -1;
    nb = &ctx->notebooks[nb_id];
    snprintf(nb->pip_requirements, sizeof(nb->pip_requirements),
             "%s", pip_req_path);
    return 0;
}

void prov_job_print(prov_job_t *job, FILE *fp)
{
    uint32_t i;

    if (!job || !fp) return;

    fprintf(fp, "--- Job: %s (%s) ---\n", job->job_name, job->job_id);
    fprintf(fp, "Walltime: %.3f s\n", job->walltime);
    fprintf(fp, "Reproducibility: %s\n", repro_level_name(job->repro_level));
    fprintf(fp, "Ref count: %u\n", job->ref_count);

    if (job->code.commit_hash[0]) {
        fprintf(fp, "Code: %s @ %s (%s)%s\n",
                job->code.repo_url, job->code.branch,
                job->code.commit_hash,
                job->code.is_dirty ? " [dirty]" : "");
    }

    fprintf(fp, "Inputs (%u):\n", job->input_count);
    for (i = 0; i < job->input_count; i++) {
        fprintf(fp, "  [%u] %s -> %s  checksum=%s\n", i,
                job->inputs[i].name, job->inputs[i].path,
                job->inputs[i].checksum);
    }

    fprintf(fp, "Outputs (%u):\n", job->output_count);
    for (i = 0; i < job->output_count; i++) {
        fprintf(fp, "  [%u] %s -> %s\n", i,
                job->outputs[i].name, job->outputs[i].path);
    }

    fprintf(fp, "Parameters (%u):\n", job->param_count);
    for (i = 0; i < job->param_count; i++) {
        fprintf(fp, "  %s = %s (%s)\n",
                job->params[i].key, job->params[i].value, job->params[i].type);
    }

    if (job->dep_count > 0) {
        fprintf(fp, "Dependencies (%u):\n", job->dep_count);
        for (i = 0; i < job->dep_count; i++) {
            fprintf(fp, "  %s v%s\n",
                    job->deps[i].name, job->deps[i].version);
        }
    }

    if (job->env_count > 0) {
        fprintf(fp, "Environment (%u):\n", job->env_count);
        for (i = 0; i < job->env_count; i++) {
            fprintf(fp, "  %s=%s\n", job->env[i].key, job->env[i].value);
        }
    }
}

void prov_manifest_write(prov_context_t *ctx, const char *path)
{
    FILE *fp;
    uint32_t i;

    if (!ctx) return;

    fp = path ? fopen(path, "w") : stdout;
    if (!fp) return;

    fprintf(fp, "=== Provenance Manifest: %s ===\n\n", ctx->project_name);

    for (i = 0; i < ctx->job_count; i++) {
        prov_job_print(&ctx->jobs[i], fp);
        fprintf(fp, "\n");
    }

    if (ctx->shared_count > 0) {
        fprintf(fp, "Shared Artifacts:\n");
        for (i = 0; i < ctx->shared_count; i++) {
            fprintf(fp, "  %s  refs=%u  can_delete=%s\n",
                    ctx->shared[i].artifact.path,
                    ctx->shared[i].ref_count,
                    ctx->shared[i].can_delete ? "yes" : "no");
        }
        fprintf(fp, "\n");
    }

    if (ctx->run_count > 0) {
        fprintf(fp, "MLflow Runs:\n");
        for (i = 0; i < ctx->run_count; i++) {
            fprintf(fp, "  %s (%s) exp=%s stage=%s params=%u metrics=%u\n",
                    ctx->runs[i].run_name, ctx->runs[i].run_id,
                    ctx->runs[i].experiment_id,
                    ctx->runs[i].lifecycle_stage,
                    ctx->runs[i].param_count,
                    ctx->runs[i].metric_count);
        }
        fprintf(fp, "\n");
    }

    if (ctx->notebook_count > 0) {
        fprintf(fp, "Notebooks:\n");
        for (i = 0; i < ctx->notebook_count; i++) {
            fprintf(fp, "  %s kernel=%s inputs=%u\n",
                    ctx->notebooks[i].notebook_path,
                    ctx->notebooks[i].kernel_name,
                    ctx->notebooks[i].input_count);
        }
        fprintf(fp, "\n");
    }

    if (path) fclose(fp);
}

const char *repro_level_name(repro_level_t level)
{
    if (level < 0 || level > REPRO_EXACT) return "unknown";
    return g_repro_names[level];
}

int prov_compute_checksum(const char *filepath, char *checksum_out,
                          size_t out_size, const char *algo)
{
    (void)algo;
    if (!filepath || !checksum_out || out_size == 0) return -1;
    snprintf(checksum_out, out_size,
             "0000000000000000000000000000000000000000000000000000000000000000");
    return 0;
}
