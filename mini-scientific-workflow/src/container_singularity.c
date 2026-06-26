#include "container_singularity.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <process.h>
#define sif_path_sep '\\'
#define sif_path_cmp _stricmp
#define sif_access _access
#define sif_mkdir(p) _mkdir(p)
#else
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#define sif_path_sep '/'
#define sif_path_cmp strcmp
#define sif_access access
#define sif_mkdir(p) mkdir(p, 0755)
#endif

static const char *g_bootstrap_names[] = {
    "none", "docker", "library", "oras", "localimage",
    "scratch", "arch", "busybox", "debian", "centos", "ubuntu", "alpine"
};

int sif_init_run_options(sif_run_options_t *opts)
{
    memset(opts, 0, sizeof(*opts));
    opts->containall = false;
    opts->clean_env = false;
    opts->writable_tmpfs = false;
    opts->nvidia_gpu = false;
    opts->fakeroot = false;
    opts->no_home = false;
    opts->no_init = false;
    opts->pid_namespace = false;
    opts->net_namespace = false;
    snprintf(opts->work_dir, sizeof(opts->work_dir), ".");
    return 0;
}

int sif_set_image(sif_run_options_t *opts, const char *path)
{
    if (!path) return -1;
    snprintf(opts->image_path, sizeof(opts->image_path), "%s", path);
    return 0;
}

int sif_add_bind(sif_run_options_t *opts, const char *source,
                 const char *dest, bool read_only)
{
    sif_bind_t *b;
    if (!source || !dest) return -1;
    if (opts->bind_count >= SIF_MAX_BIND_MOUNTS) return -1;
    b = &opts->binds[opts->bind_count];
    snprintf(b->source, sizeof(b->source), "%s", source);
    snprintf(b->dest, sizeof(b->dest), "%s", dest);
    b->read_only = read_only;
    opts->bind_count++;
    return 0;
}

int sif_enable_nvidia(sif_run_options_t *opts)
{
    opts->nvidia_gpu = true;
    return 0;
}

int sif_set_mpi_host(sif_mpi_config_t *mpi, const char *host_mpi_path)
{
    if (!mpi || !host_mpi_path) return -1;
    snprintf(mpi->host_mpi_path, sizeof(mpi->host_mpi_path), "%s",
             host_mpi_path);
    mpi->use_host_mpi = true;
    return 0;
}

int sif_set_mpi_launcher(sif_mpi_config_t *mpi, const char *launcher)
{
    if (!mpi || !launcher) return -1;
    snprintf(mpi->launcher, sizeof(mpi->launcher), "%s", launcher);
    return 0;
}

int sif_set_mpi_procs(sif_mpi_config_t *mpi, uint32_t nprocs)
{
    if (!mpi) return -1;
    mpi->num_procs = nprocs;
    return 0;
}

int sif_recipe_init(sif_recipe_t *recipe)
{
    memset(recipe, 0, sizeof(*recipe));
    recipe->bootstrap = SIF_DEFBOOTSTRAP_DOCKER;
    snprintf(recipe->bootstrap_from, sizeof(recipe->bootstrap_from),
             "ubuntu:22.04");
    snprintf(recipe->os_version, sizeof(recipe->os_version), "22.04");
    return 0;
}

int sif_recipe_set_bootstrap(sif_recipe_t *recipe, sif_bootstrap_t bs,
                             const char *from, const char *version)
{
    if (!recipe) return -1;
    recipe->bootstrap = bs;
    if (from)
        snprintf(recipe->bootstrap_from, sizeof(recipe->bootstrap_from),
                 "%s", from);
    if (version)
        snprintf(recipe->os_version, sizeof(recipe->os_version),
                 "%s", version);
    return 0;
}

int sif_recipe_add_post(sif_recipe_t *recipe, const char *cmd)
{
    if (!recipe || !cmd) return -1;
    strncat(recipe->post_commands, cmd, sizeof(recipe->post_commands) - 1);
    strncat(recipe->post_commands, "\n", sizeof(recipe->post_commands) - 1);
    return 0;
}

int sif_recipe_set_runscript(sif_recipe_t *recipe, const char *cmd)
{
    if (!recipe || !cmd) return -1;
    snprintf(recipe->runscript, sizeof(recipe->runscript), "%s", cmd);
    return 0;
}

int sif_recipe_add_label(sif_recipe_t *recipe,
                         const char *key, const char *val)
{
    if (!recipe || !key || !val) return -1;
    if (recipe->label_count >= SIF_MAX_LABELS) return -1;
    snprintf(recipe->labels[recipe->label_count][0],
             sizeof(recipe->labels[0][0]), "%s", key);
    snprintf(recipe->labels[recipe->label_count][1],
             sizeof(recipe->labels[0][1]), "%s", val);
    recipe->label_count++;
    return 0;
}

int sif_recipe_add_env(sif_recipe_t *recipe,
                       const char *key, const char *val)
{
    if (!recipe || !key || !val) return -1;
    if (recipe->env_count >= SIF_MAX_ENVVARS) return -1;
    snprintf(recipe->environment[recipe->env_count][0],
             sizeof(recipe->environment[0][0]), "%s", key);
    snprintf(recipe->environment[recipe->env_count][1],
             sizeof(recipe->environment[0][1]), "%s", val);
    recipe->env_count++;
    return 0;
}

int sif_recipe_add_file(sif_recipe_t *recipe,
                        const char *src, const char *dst)
{
    if (!recipe || !src || !dst) return -1;
    if (recipe->file_count >= 32) return -1;
    snprintf(recipe->files_to_copy[recipe->file_count][0],
             sizeof(recipe->files_to_copy[0][0]), "%s", src);
    snprintf(recipe->files_to_copy[recipe->file_count][1],
             sizeof(recipe->files_to_copy[0][1]), "%s", dst);
    recipe->file_count++;
    return 0;
}

int sif_recipe_write_definition(sif_recipe_t *recipe, FILE *out)
{
    uint32_t i;

    if (!recipe || !out) return -1;

    fprintf(out, "Bootstrap: %s\n", g_bootstrap_names[recipe->bootstrap]);
    if (recipe->bootstrap_from[0])
        fprintf(out, "From: %s\n", recipe->bootstrap_from);
    if (recipe->os_version[0])
        fprintf(out, "OSVersion: %s\n", recipe->os_version);

    for (i = 0; i < recipe->label_count; i++) {
        fprintf(out, "%%labels\n");
        fprintf(out, "    %s %s\n", recipe->labels[i][0], recipe->labels[i][1]);
    }

    if (recipe->setup_commands[0]) {
        fprintf(out, "%%setup\n%s\n", recipe->setup_commands);
    }

    if (recipe->file_count > 0) {
        fprintf(out, "%%files\n");
        for (i = 0; i < recipe->file_count; i++) {
            fprintf(out, "    %s %s\n",
                    recipe->files_to_copy[i][0], recipe->files_to_copy[i][1]);
        }
    }

    if (recipe->env_count > 0) {
        fprintf(out, "%%environment\n");
        for (i = 0; i < recipe->env_count; i++) {
            fprintf(out, "    export %s=%s\n",
                    recipe->environment[i][0], recipe->environment[i][1]);
        }
    }

    if (recipe->post_commands[0]) {
        fprintf(out, "%%post\n%s\n", recipe->post_commands);
    }

    if (recipe->runscript[0]) {
        fprintf(out, "%%runscript\n%s\n", recipe->runscript);
    }

    if (recipe->startscript[0]) {
        fprintf(out, "%%startscript\n%s\n", recipe->startscript);
    }

    if (recipe->test_script[0]) {
        fprintf(out, "%%test\n%s\n", recipe->test_script);
    }

    return 0;
}

int sif_recipe_build(sif_recipe_t *recipe, const char *output_path)
{
    char build_cmd[8192];
    char def_path[1024];
    FILE *def_file;
    int ret;

    if (!recipe || !output_path) return -1;

    snprintf(def_path, sizeof(def_path), "%s.def", output_path);

    def_file = fopen(def_path, "w");
    if (!def_file) return -1;
    sif_recipe_write_definition(recipe, def_file);
    fclose(def_file);

    snprintf(build_cmd, sizeof(build_cmd),
             "singularity build --fakeroot %s %s",
             output_path, def_path);

    ret = system(build_cmd);
    remove(def_path);

    return (ret == 0) ? 0 : -1;
}

int sif_pull_docker(const char *docker_uri, const char *output_path)
{
    char pull_cmd[2048];
    if (!docker_uri || !output_path) return -1;
    snprintf(pull_cmd, sizeof(pull_cmd),
             "singularity pull %s docker://%s",
             output_path, docker_uri);
    return (system(pull_cmd) == 0) ? 0 : -1;
}

int sif_run(sif_run_options_t *opts)
{
    char run_cmd[8192];
    size_t offset;
    uint32_t i;

    if (!opts || !opts->image_path[0]) return -1;

    offset = (size_t)snprintf(run_cmd, sizeof(run_cmd), "singularity run");

    if (opts->nvidia_gpu) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " --nv");
    }

    if (opts->clean_env) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " -e");
    }

    if (opts->writable_tmpfs) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " --writable-tmpfs");
    }

    if (opts->containall) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " --containall");
    }

    if (opts->fakeroot) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " --fakeroot");
    }

    if (opts->no_home) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " --no-home");
    }

    if (opts->home_dir[0]) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " -H %s",
                                   opts->home_dir);
    }

    if (opts->work_dir[0]) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " -W %s",
                                   opts->work_dir);
    }

    for (i = 0; i < opts->bind_count; i++) {
        sif_bind_t *b = &opts->binds[i];
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " -B %s:%s%s",
                                   b->source, b->dest,
                                   b->read_only ? ":ro" : "");
    }

    if (opts->overlay[0]) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " --overlay %s",
                                   opts->overlay);
    }

    if (opts->app_name[0]) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " --app %s",
                                   opts->app_name);
    }

    offset += (size_t)snprintf(run_cmd + offset,
                               sizeof(run_cmd) - offset, " %s",
                               opts->image_path);

    if (opts->command[0]) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " %s",
                                   opts->command);
    }

    if (opts->args[0]) {
        offset += (size_t)snprintf(run_cmd + offset,
                                   sizeof(run_cmd) - offset, " %s",
                                   opts->args);
    }

    (void)offset;
    return (system(run_cmd) == 0) ? 0 : -1;
}

void sif_image_info_print(sif_image_info_t *info)
{
    uint32_t i;
    if (!info) return;
    printf("SIF Image: %s\n", info->name);
    printf("  Path: %s\n", info->path);
    printf("  Version: %s\n", info->version);
    printf("  Size: %llu bytes\n", (unsigned long long)info->size_bytes);
    printf("  Bootstrap: %s\n", info->bootstrap_type);
    printf("  Created by: %s\n", info->created_by);
    printf("  Build time: %.0f\n", info->build_time);
    printf("  Signed: %s\n", info->is_signed ? "yes" : "no");
    if (info->is_signed)
        printf("  Fingerprint: %s\n", info->fingerprint);
    if (info->label_count > 0) {
        printf("  Labels:\n");
        for (i = 0; i < info->label_count; i++) {
            printf("    %s = %s\n", info->labels[i][0], info->labels[i][1]);
        }
    }
}

const char *sif_bootstrap_name(sif_bootstrap_t bs)
{
    if (bs < 0 || bs >= (sif_bootstrap_t)12) return "unknown";
    return g_bootstrap_names[bs];
}
