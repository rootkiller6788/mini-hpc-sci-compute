#ifndef CONTAINER_SINGULARITY_H
#define CONTAINER_SINGULARITY_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
   Container: Singularity/Apptainer (HPC-friendly, no root daemon)
   ======================================================================== */

#define SIF_MAX_PATH        1024
#define SIF_MAX_BIND_MOUNTS 64
#define SIF_MAX_LABELS      32
#define SIF_MAX_ENVVARS     64
#define SIF_MAX_MPI_PROCS   256

/* ------------------------------------------------------------------------
   SIF (Singularity Image Format) — immutable squashfs
   ------------------------------------------------------------------------ */
typedef enum {
    SIF_DEFBOOTSTRAP_NONE,
    SIF_DEFBOOTSTRAP_DOCKER,
    SIF_DEFBOOTSTRAP_LIBRARY,
    SIF_DEFBOOTSTRAP_ORAS,
    SIF_DEFBOOTSTRAP_LOCALIMAGE,
    SIF_DEFBOOTSTRAP_SCRATCH,
    SIF_DEFBOOTSTRAP_ARCH,
    SIF_DEFBOOTSTRAP_BUSYBOX,
    SIF_DEFBOOTSTRAP_DEBIAN,
    SIF_DEFBOOTSTRAP_CENTOS,
    SIF_DEFBOOTSTRAP_UBUNTU,
    SIF_DEFBOOTSTRAP_ALPINE
} sif_bootstrap_t;

/* ------------------------------------------------------------------------
   Bind mount specification
   ------------------------------------------------------------------------ */
typedef struct {
    char source[SIF_MAX_PATH];
    char dest[SIF_MAX_PATH];
    bool read_only;
} sif_bind_t;

/* ------------------------------------------------------------------------
   MPI in container configuration
   ------------------------------------------------------------------------ */
typedef struct {
    bool    use_host_mpi;
    char    host_mpi_path[SIF_MAX_PATH];
    char    launcher[SIF_MAX_PATH];
    bool    use_pmi;
    uint32_t num_procs;
    char    hostfile[SIF_MAX_PATH];
} sif_mpi_config_t;

/* ------------------------------------------------------------------------
   .def file recipe
   ------------------------------------------------------------------------ */
typedef struct {
    sif_bootstrap_t bootstrap;
    char    bootstrap_from[SIF_MAX_PATH];
    char    os_version[64];

    char    setup_commands[4096];
    char    post_commands[4096];
    char    runscript[2048];
    char    startscript[2048];
    char    test_script[2048];

    char    labels[SIF_MAX_LABELS][2][256];
    uint32_t label_count;

    char    environment[SIF_MAX_ENVVARS][2][512];
    uint32_t env_count;

    char    files_to_copy[32][2][SIF_MAX_PATH];
    uint32_t file_count;
} sif_recipe_t;

/* ------------------------------------------------------------------------
   Container runtime options
   ------------------------------------------------------------------------ */
typedef struct {
    char    image_path[SIF_MAX_PATH];
    char    work_dir[SIF_MAX_PATH];
    char    home_dir[SIF_MAX_PATH];

    sif_bind_t  binds[SIF_MAX_BIND_MOUNTS];
    uint32_t    bind_count;

    bool    nvidia_gpu;
    bool    clean_env;
    bool    writable_tmpfs;
    bool    containall;
    bool    fakeroot;
    bool    pid_namespace;
    bool    net_namespace;

    char    overlay[SIF_MAX_PATH];
    bool    no_home;
    bool    no_init;

    sif_mpi_config_t mpi;

    char    app_name[256];
    char    command[SIF_MAX_PATH];
    char    args[2048];
} sif_run_options_t;

/* ------------------------------------------------------------------------
   Container image info
   ------------------------------------------------------------------------ */
typedef struct {
    char    path[SIF_MAX_PATH];
    char    name[256];
    char    version[64];
    uint64_t size_bytes;
    bool    is_signed;
    char    fingerprint[128];

    char    bootstrap_type[64];
    char    created_by[256];
    double  build_time;

    char    labels[64][2][256];
    uint32_t label_count;
} sif_image_info_t;

/* ------------------------------------------------------------------------
   Container management API
   ------------------------------------------------------------------------ */
int  sif_init_run_options(sif_run_options_t *opts);
int  sif_set_image(sif_run_options_t *opts, const char *path);

/* Bind mount: host directories into container */
int  sif_add_bind(sif_run_options_t *opts, const char *source,
                  const char *dest, bool read_only);

/* NVIDIA GPU support: --nv flag */
int  sif_enable_nvidia(sif_run_options_t *opts);

/* MPI in container: host MPI with container libraries */
int  sif_set_mpi_host(sif_mpi_config_t *mpi, const char *host_mpi_path);
int  sif_set_mpi_launcher(sif_mpi_config_t *mpi, const char *launcher);
int  sif_set_mpi_procs(sif_mpi_config_t *mpi, uint32_t nprocs);

/* Build recipe: .def file → bootstrap, %post, %runscript */
int  sif_recipe_init(sif_recipe_t *recipe);
int  sif_recipe_set_bootstrap(sif_recipe_t *recipe, sif_bootstrap_t bs,
                              const char *from, const char *version);
int  sif_recipe_add_post(sif_recipe_t *recipe, const char *cmd);
int  sif_recipe_set_runscript(sif_recipe_t *recipe, const char *cmd);
int  sif_recipe_add_label(sif_recipe_t *recipe,
                          const char *key, const char *val);
int  sif_recipe_add_env(sif_recipe_t *recipe,
                        const char *key, const char *val);
int  sif_recipe_add_file(sif_recipe_t *recipe,
                         const char *src, const char *dst);
int  sif_recipe_write_definition(sif_recipe_t *recipe, FILE *out);
int  sif_recipe_build(sif_recipe_t *recipe,
                      const char *output_path);

/* Docker compatibility: pull docker image, convert */
int  sif_pull_docker(const char *docker_uri, const char *output_path);

/* Runtime: execute container */
int  sif_run(sif_run_options_t *opts);

/* Legacy alias (Apptainer/Singularity compatibility) */
#define apptainer_run           sif_run
#define apptainer_build         sif_recipe_build
#define singularity_pull_docker sif_pull_docker

/* Utility */
void sif_image_info_print(sif_image_info_t *info);
const char *sif_bootstrap_name(sif_bootstrap_t bs);

#ifdef __cplusplus
}
#endif

#endif /* CONTAINER_SINGULARITY_H */
