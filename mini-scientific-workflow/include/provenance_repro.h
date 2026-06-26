#ifndef PROVENANCE_REPRO_H
#define PROVENANCE_REPRO_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
   Scientific provenance: record all inputs, parameters, code version,
   environment, outputs
   ======================================================================== */

#define PROV_MAX_PATH          1024
#define PROV_MAX_NAME          256
#define PROV_MAX_INPUTS        128
#define PROV_MAX_OUTPUTS       128
#define PROV_MAX_PARAMS        256
#define PROV_MAX_ENVVARS       128
#define PROV_MAX_DEPENDENCIES  64
#define PROV_MAX_MLFLOW_RUNS   256
#define PROV_MAX_MLFLOW_PARAMS 256
#define PROV_MAX_MLFLOW_METRICS 256
#define PROV_MAX_MLFLOW_TAGS   64
#define PROV_MAX_NOTEBOOK_INPUTS 32

/* ------------------------------------------------------------------------
   Reproducibility level
   ------------------------------------------------------------------------ */
typedef enum {
    REPRO_NONE,           /* no provenance recorded */
    REPRO_REPLICABLE,     /* statistically similar */
    REPRO_EXACT           /* bitwise identical (hard) */
} repro_level_t;

/* ------------------------------------------------------------------------
   Input/output artifact descriptor
   ------------------------------------------------------------------------ */
typedef struct {
    char     path[PROV_MAX_PATH];
    char     name[PROV_MAX_NAME];
    char     checksum[129];
    char     checksum_algo[32];
    uint64_t size_bytes;
    char     format[64];
    time_t   timestamp;
} prov_artifact_t;

/* ------------------------------------------------------------------------
   Parameter descriptor
   ------------------------------------------------------------------------ */
typedef struct {
    char  key[PROV_MAX_NAME];
    char  value[PROV_MAX_PATH];
    char  type[32];
    char  description[256];
} prov_param_t;

/* ------------------------------------------------------------------------
   Environment variable descriptor
   ------------------------------------------------------------------------ */
typedef struct {
    char key[PROV_MAX_NAME];
    char value[PROV_MAX_PATH];
} prov_envvar_t;

/* ------------------------------------------------------------------------
   Code version descriptor
   ------------------------------------------------------------------------ */
typedef struct {
    char  repo_url[PROV_MAX_PATH];
    char  branch[128];
    char  commit_hash[65];
    bool  is_dirty;
    char  build_command[PROV_MAX_PATH];
    char  compiler[64];
    char  compiler_flags[256];
} prov_code_version_t;

/* ------------------------------------------------------------------------
   Dependency descriptor
   ------------------------------------------------------------------------ */
typedef struct {
    char name[PROV_MAX_NAME];
    char version[64];
    char source[PROV_MAX_PATH];
} prov_dependency_t;

/* ------------------------------------------------------------------------
   Workflow provenance: job definition, inputs→outputs graph
   ------------------------------------------------------------------------ */
typedef struct {
    char     job_name[PROV_MAX_NAME];
    char     job_id[PROV_MAX_NAME];
    uint32_t ref_count;

    prov_artifact_t inputs[PROV_MAX_INPUTS];
    uint32_t         input_count;

    prov_artifact_t outputs[PROV_MAX_OUTPUTS];
    uint32_t         output_count;

    prov_param_t   params[PROV_MAX_PARAMS];
    uint32_t        param_count;

    prov_code_version_t code;
    prov_envvar_t       env[PROV_MAX_ENVVARS];
    uint32_t             env_count;
    prov_dependency_t    deps[PROV_MAX_DEPENDENCIES];
    uint32_t             dep_count;

    double  start_time;
    double  end_time;
    double  walltime;

    repro_level_t repro_level;
} prov_job_t;

/* ------------------------------------------------------------------------
   Reference counting: shared intermediate data
   ------------------------------------------------------------------------ */
typedef struct {
    prov_artifact_t artifact;
    uint32_t        ref_count;
    bool            can_delete;
    char            pinned_by[PROV_MAX_NAME];
    time_t          last_access;
} prov_shared_data_t;

/* ------------------------------------------------------------------------
   Experiment management: MLflow model
   ------------------------------------------------------------------------ */
typedef struct {
    char    experiment_id[PROV_MAX_NAME];
    char    experiment_name[PROV_MAX_NAME];
    char    artifact_location[PROV_MAX_PATH];
} prov_mlflow_experiment_t;

typedef struct {
    char    run_id[PROV_MAX_NAME];
    char    run_name[PROV_MAX_NAME];
    char    experiment_id[PROV_MAX_NAME];

    /* parameters */
    prov_param_t params[PROV_MAX_MLFLOW_PARAMS];
    uint32_t      param_count;

    /* metrics */
    struct {
        char   key[PROV_MAX_NAME];
        double value;
        double timestamp;
        uint32_t step;
    } metrics[PROV_MAX_MLFLOW_METRICS];
    uint32_t metric_count;

    /* tags */
    struct {
        char key[PROV_MAX_NAME];
        char value[256];
    } tags[PROV_MAX_MLFLOW_TAGS];
    uint32_t tag_count;

    /* artifacts */
    prov_artifact_t artifacts[PROV_MAX_OUTPUTS];
    uint32_t         artifact_count;

    char    lifecycle_stage[32];
    double  start_time;
    double  end_time;

    repro_level_t repro_level;
} prov_mlflow_run_t;

/* ------------------------------------------------------------------------
   Notebooks: Jupyter reproducible environment
   ------------------------------------------------------------------------ */
typedef struct {
    char    notebook_path[PROV_MAX_PATH];
    char    kernel_name[PROV_MAX_NAME];
    char    kernel_version[64];
    char    python_version[32];

    char    inputs[PROV_MAX_NOTEBOOK_INPUTS][PROV_MAX_PATH];
    uint32_t input_count;

    prov_dependency_t   deps[PROV_MAX_DEPENDENCIES];
    uint32_t             dep_count;
    prov_envvar_t        env[PROV_MAX_ENVVARS];
    uint32_t             env_count;

    /* locked environment */
    char    conda_env_path[PROV_MAX_PATH];
    char    pip_requirements[PROV_MAX_PATH];
    char    docker_image[PROV_MAX_PATH];

    prov_code_version_t code;

    double  execution_time;
    char    output_hash[129];
} prov_notebook_t;

/* ------------------------------------------------------------------------
   Main provenance context
   ------------------------------------------------------------------------ */
typedef struct {
    char  project_name[PROV_MAX_NAME];
    char  provenance_dir[PROV_MAX_PATH];
    bool  track_env;

    prov_job_t         jobs[PROV_MAX_DEPENDENCIES];
    uint32_t            job_count;

    prov_shared_data_t shared[PROV_MAX_OUTPUTS];
    uint32_t            shared_count;

    prov_mlflow_experiment_t experiments[16];
    uint32_t                   experiment_count;

    prov_mlflow_run_t   runs[PROV_MAX_MLFLOW_RUNS];
    uint32_t             run_count;

    prov_notebook_t     notebooks[8];
    uint32_t             notebook_count;

    char git_repo[PROV_MAX_PATH];
    char output_manifest[PROV_MAX_PATH];
} prov_context_t;

/* ------------------------------------------------------------------------
   Provenance API
   ------------------------------------------------------------------------ */
int  prov_init(prov_context_t *ctx, const char *project_name);
void prov_destroy(prov_context_t *ctx);

/* Job lifecycle */
uint32_t prov_job_begin(prov_context_t *ctx, const char *job_name);
int      prov_job_end(prov_context_t *ctx, uint32_t job_id);
int      prov_job_add_input(prov_context_t *ctx, uint32_t job_id,
                            const char *name, const char *path);
int      prov_job_add_output(prov_context_t *ctx, uint32_t job_id,
                             const char *name, const char *path);
int      prov_job_add_param(prov_context_t *ctx, uint32_t job_id,
                            const char *key, const char *value,
                            const char *type);
int      prov_job_set_code_version(prov_context_t *ctx, uint32_t job_id,
                                   const prov_code_version_t *code);
int      prov_job_add_env(prov_context_t *ctx, uint32_t job_id,
                          const char *key, const char *value);
int      prov_job_add_dependency(prov_context_t *ctx, uint32_t job_id,
                                 const char *name, const char *version);

/* Reproducibility */
int  prov_set_repro_level(prov_context_t *ctx, uint32_t job_id,
                          repro_level_t level);
int  prov_verify_reproducibility(prov_context_t *ctx, uint32_t job_id,
                                 bool *exact, bool *replicable);

/* Reference counting: shared intermediate data */
int  prov_shared_register(prov_context_t *ctx, const char *name,
                          const char *path);
int  prov_shared_ref_inc(prov_context_t *ctx, const char *path);
int  prov_shared_ref_dec(prov_context_t *ctx, const char *path);

/* Experiment management: MLflow model */
int  prov_mlflow_create_experiment(prov_context_t *ctx,
                                   const char *name,
                                   const char *artifact_loc);
int  prov_mlflow_start_run(prov_context_t *ctx,
                           const char *experiment_name,
                           const char *run_name,
                           uint32_t *run_id);
int  prov_mlflow_end_run(prov_context_t *ctx, uint32_t run_id);
int  prov_mlflow_log_param(prov_context_t *ctx, uint32_t run_id,
                           const char *key, const char *value);
int  prov_mlflow_log_metric(prov_context_t *ctx, uint32_t run_id,
                            const char *key, double value, uint32_t step);
int  prov_mlflow_log_artifact(prov_context_t *ctx, uint32_t run_id,
                              const char *path);
int  prov_mlflow_set_tag(prov_context_t *ctx, uint32_t run_id,
                         const char *key, const char *value);

/* Notebooks: Jupyter reproducible environment */
int  prov_notebook_register(prov_context_t *ctx, const char *path,
                            const char *kernel_name);
int  prov_notebook_add_input(prov_context_t *ctx, uint32_t nb_id,
                             const char *path);
int  prov_notebook_set_conda_env(prov_context_t *ctx, uint32_t nb_id,
                                 const char *env_path);
int  prov_notebook_set_docker_image(prov_context_t *ctx, uint32_t nb_id,
                                    const char *image);
int  prov_notebook_lock_dependencies(prov_context_t *ctx, uint32_t nb_id,
                                     const char *pip_req_path);

/* Output */
void prov_job_print(prov_job_t *job, FILE *fp);
void prov_manifest_write(prov_context_t *ctx, const char *path);
const char *repro_level_name(repro_level_t level);

/* Utility */
int  prov_compute_checksum(const char *filepath, char *checksum_out,
                           size_t out_size, const char *algo);

#ifdef __cplusplus
}
#endif

#endif /* PROVENANCE_REPRO_H */
