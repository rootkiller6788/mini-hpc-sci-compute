#include "hpc_storage_io.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

void lustre_init(lustre_fs_t *fs, const char *name, const char *mount)
{
    if (!fs) return;
    memset(fs, 0, sizeof(lustre_fs_t));
    if (name) strncpy(fs->fs_name, name, LUSTRE_MAX_FILENAME - 1);
    if (mount) strncpy(fs->mount_point, mount, LUSTRE_MAX_MOUNT - 1);
    fs->default_stripe_size = LUSTRE_DEFAULT_STRIPE_SIZE;
    fs->default_stripe_count = 1;
    fs->default_policy = STRIPE_POLICY_BOTH;
    fs->block_size = 4194304;
}

void lustre_add_ost(lustre_fs_t *fs, uint64_t capacity_tb, double bw_mbs,
                     const char *server)
{
    if (!fs || fs->ost_count >= LUSTRE_MAX_OST) return;
    lustre_ost_t *ost = &fs->ost[fs->ost_count++];
    ost->index = fs->ost_count;
    ost->capacity_tb = capacity_tb;
    ost->bandwidth_mbs = bw_mbs;
    if (server) strncpy(ost->server, server, LUSTRE_MAX_FILENAME - 1);
    ost->online = true;
    ost->degraded = false;
    ost->in_recovery = false;
    fs->total_capacity_tb += capacity_tb;
    fs->aggregate_read_bw_mbs += bw_mbs;
    fs->aggregate_write_bw_mbs += bw_mbs * 0.85;
}

void lustre_add_mdt(lustre_fs_t *fs, uint64_t capacity_tb, double bw_mbs,
                     const char *server)
{
    if (!fs || fs->mdt_count >= LUSTRE_MAX_MDT) return;
    lustre_mdt_t *mdt = &fs->mdt[fs->mdt_count++];
    mdt->index = fs->mdt_count;
    mdt->capacity_tb = capacity_tb;
    mdt->bandwidth_mbs = bw_mbs;
    if (server) strncpy(mdt->server, server, LUSTRE_MAX_FILENAME - 1);
    mdt->online = true;
    mdt->files_count = 0;
    mdt->iops = 50000.0;
}

bool lustre_mount(lustre_fs_t *fs)
{
    if (!fs) return false;
    fs->mounted = true;
    printf("[lustre] Mounted %s on %s\n", fs->fs_name, fs->mount_point);
    return true;
}

bool lustre_unmount(lustre_fs_t *fs)
{
    if (!fs) return false;
    fs->mounted = false;
    printf("[lustre] Unmounted %s\n", fs->fs_name);
    return true;
}

void lustre_set_stripe(lustre_fs_t *fs, const char *path,
                        uint64_t stripe_size, uint32_t stripe_count)
{
    if (!fs || !path) return;
    fs->default_stripe_size = stripe_size;
    fs->default_stripe_count = stripe_count;
    printf("[lustre] %s: stripe_size=%lu stripe_count=%u\n",
           path, (unsigned long)stripe_size, stripe_count);
}

void lustre_get_stripe(lustre_fs_t *fs, const char *path,
                        lustre_stripe_info_t *info)
{
    if (!fs || !path || !info) return;
    memset(info, 0, sizeof(lustre_stripe_info_t));
    info->stripe_size = fs->default_stripe_size;
    info->stripe_count = fs->default_stripe_count;
    info->starting_ost = 0;
    info->ost_count = fs->ost_count < info->stripe_count ? fs->ost_count : info->stripe_count;
    for (uint32_t i = 0; i < info->ost_count; i++)
        info->ost_indices[i] = i;
    (void)path;
}

double lustre_write_benchmark(const lustre_fs_t *fs, uint64_t file_size,
                               uint32_t stripe_count, uint32_t num_clients)
{
    if (!fs || fs->ost_count == 0) return 0.0;
    double raw_bw = fs->aggregate_write_bw_mbs;
    double stripe_factor = (double)stripe_count / (double)(fs->ost_count > 0 ? fs->ost_count : 1);
    if (stripe_factor > 1.0) stripe_factor = 1.0;
    double client_scale = sqrt((double)num_clients);
    double achieved = raw_bw * stripe_factor * client_scale * 0.80;
    double time_s = (double)file_size / (achieved * 1048576.0);
    printf("[lustre] Write benchmark: %.0f MB, %u stripes, %u clients -> %.1f MB/s, %.2f s\n",
           (double)file_size, stripe_count, num_clients, achieved, time_s);
    return achieved;
}

double lustre_read_benchmark(const lustre_fs_t *fs, uint64_t file_size,
                              uint32_t stripe_count, uint32_t num_clients)
{
    if (!fs || fs->ost_count == 0) return 0.0;
    double raw_bw = fs->aggregate_read_bw_mbs;
    double stripe_factor = (double)stripe_count / (double)(fs->ost_count > 0 ? fs->ost_count : 1);
    if (stripe_factor > 1.0) stripe_factor = 1.0;
    double client_scale = sqrt((double)num_clients);
    double achieved = raw_bw * stripe_factor * client_scale * 0.90;
    double time_s = (double)file_size / (achieved * 1048576.0);
    printf("[lustre] Read benchmark:  %.0f MB, %u stripes, %u clients -> %.1f MB/s, %.2f s\n",
           (double)file_size, stripe_count, num_clients, achieved, time_s);
    return achieved;
}

void lustre_print_info(const lustre_fs_t *fs)
{
    if (!fs) return;
    printf("=== Lustre: %s ===\n", fs->fs_name);
    printf("  Mount: %s  Status: %s\n", fs->mount_point, fs->mounted ? "mounted" : "unmounted");
    printf("  OSTs: %u  MDTs: %u  Capacity: %lu TB\n",
           fs->ost_count, fs->mdt_count, (unsigned long)fs->total_capacity_tb);
    printf("  Read BW:  %.1f MB/s\n", fs->aggregate_read_bw_mbs);
    printf("  Write BW: %.1f MB/s\n", fs->aggregate_write_bw_mbs);
    printf("  Default Stripe: %u x %lu MB\n",
           fs->default_stripe_count, (unsigned long)(fs->default_stripe_size / 1048576));
}

double lustre_optimal_stripe_size(uint64_t file_size, uint32_t ost_count)
{
    if (ost_count == 0) return LUSTRE_DEFAULT_STRIPE_SIZE;
    uint64_t per_ost = file_size / ost_count;
    if (per_ost < 1048576) return 1048576;
    if (per_ost > 1073741824) return 1073741824;
    return (double)per_ost;
}

void gpfs_init(gpfs_fs_t *fs, const char *name, const char *mount)
{
    if (!fs) return;
    memset(fs, 0, sizeof(gpfs_fs_t));
    if (name) strncpy(fs->fs_name, name, LUSTRE_MAX_FILENAME - 1);
    if (mount) strncpy(fs->mount_point, mount, LUSTRE_MAX_MOUNT - 1);
    fs->block_size = GPFS_DEFAULT_BLOCK;
    fs->replication_factor = 2;
    fs->data_replicas = 2;
    fs->metadata_replicas = 2;
}

void gpfs_add_nsd(gpfs_fs_t *fs, uint64_t capacity_tb, const char *server,
                   bool is_metadata)
{
    if (!fs || fs->nsd_count >= GPFS_MAX_NSD) return;
    gpfs_nsd_t *nsd = &fs->nsds[fs->nsd_count];
    nsd->nsd_index = fs->nsd_count + 1;
    snprintf(nsd->nsd_name, sizeof(nsd->nsd_name), "nsd%02u", nsd->nsd_index);
    if (server) strncpy(nsd->server, server, LUSTRE_MAX_FILENAME - 1);
    nsd->capacity_tb = capacity_tb;
    nsd->online = true;
    nsd->block_size = fs->block_size;
    nsd->is_metadata = is_metadata;
    fs->total_capacity_tb += capacity_tb;
    fs->nsd_count++;
}

bool gpfs_mount(gpfs_fs_t *fs)
{
    if (!fs) return false;
    fs->mounted = true;
    printf("[gpfs] Mounted %s on %s\n", fs->fs_name, fs->mount_point);
    return true;
}

void gpfs_print_info(const gpfs_fs_t *fs)
{
    if (!fs) return;
    printf("=== GPFS: %s ===\n", fs->fs_name);
    printf("  Mount: %s  Status: %s\n", fs->mount_point, fs->mounted ? "mounted" : "unmounted");
    printf("  NSDs: %u  Capacity: %lu TB  Block: %lu MB\n",
           fs->nsd_count, (unsigned long)fs->total_capacity_tb,
           (unsigned long)(fs->block_size / 1048576));
    printf("  Replication: %u (data=%u meta=%u)\n",
           fs->replication_factor, fs->data_replicas, fs->metadata_replicas);
    printf("  AFM: %s  Compression: %s\n",
           fs->afm_enabled ? "on" : "off",
           fs->compression_enabled ? "on" : "off");
}

void burst_buffer_init(burst_buffer_t *bb, uint64_t capacity_tb, uint64_t num_nvme)
{
    if (!bb) return;
    memset(bb, 0, sizeof(burst_buffer_t));
    bb->capacity_tb = capacity_tb;
    bb->used_tb = 0;
    bb->num_nvme_devices = num_nvme;
    bb->write_bw_gbs = (double)num_nvme * 3.5;
    bb->read_bw_gbs = (double)num_nvme * 3.8;
    bb->endurance_dwpd = 3.0;
    bb->active = true;
    bb->draining = false;
}

double burst_buffer_stage_in(burst_buffer_t *bb, uint64_t data_size_gb)
{
    if (!bb || !bb->active) return 0.0;
    double time_s = (double)data_size_gb / bb->read_bw_gbs;
    if (bb->used_tb * 1024 + data_size_gb <= bb->capacity_tb * 1024)
        bb->used_tb += data_size_gb / 1024;
    printf("[burst_buffer] Stage-in %lu GB in %.2f s (%.1f GB/s)\n",
           (unsigned long)data_size_gb, time_s, bb->read_bw_gbs);
    return time_s;
}

double burst_buffer_stage_out(burst_buffer_t *bb, uint64_t data_size_gb)
{
    if (!bb || !bb->active) return 0.0;
    double time_s = (double)data_size_gb / bb->write_bw_gbs;
    if (bb->used_tb * 1024 >= data_size_gb)
        bb->used_tb -= data_size_gb / 1024;
    printf("[burst_buffer] Stage-out %lu GB in %.2f s (%.1f GB/s)\n",
           (unsigned long)data_size_gb, time_s, bb->write_bw_gbs);
    return time_s;
}

void burst_buffer_print_info(const burst_buffer_t *bb)
{
    if (!bb) return;
    printf("=== Burst Buffer ===\n");
    printf("  Capacity: %lu TB  Used: %lu TB\n",
           (unsigned long)bb->capacity_tb, (unsigned long)bb->used_tb);
    printf("  NVMe: %lu  Write: %.1f GB/s  Read: %.1f GB/s\n",
           (unsigned long)bb->num_nvme_devices, bb->write_bw_gbs, bb->read_bw_gbs);
    printf("  Endurance: %.1f DWPD  Active: %s\n",
           bb->endurance_dwpd, bb->active ? "yes" : "no");
}

double mpi_io_benchmark_write(const mpi_io_config_t *config)
{
    if (!config) return 0.0;
    double per_proc_bw = 500.0;
    if (config->mode == MPI_IO_COLLECTIVE || config->mode == MPI_IO_TWO_PHASE)
        per_proc_bw = 800.0;
    double total_bw = per_proc_bw * sqrt((double)config->num_procs);
    double stripe_boost = 1.0;
    if (config->stripe_count > 1) stripe_boost = sqrt((double)config->stripe_count);
    double achieved = total_bw * stripe_boost * 0.85;
    double time_s = (double)config->file_size_bytes / (achieved * 1048576.0);
    printf("[mpi-io] Write: mode=%d procs=%u -> %.1f MB/s, %.2f s\n",
           (int)config->mode, config->num_procs, achieved, time_s);
    return achieved;
}

double mpi_io_benchmark_read(const mpi_io_config_t *config)
{
    if (!config) return 0.0;
    double per_proc_bw = 600.0;
    if (config->mode == MPI_IO_COLLECTIVE || config->mode == MPI_IO_TWO_PHASE)
        per_proc_bw = 950.0;
    double total_bw = per_proc_bw * sqrt((double)config->num_procs);
    double stripe_boost = 1.0;
    if (config->stripe_count > 1) stripe_boost = sqrt((double)config->stripe_count);
    double achieved = total_bw * stripe_boost * 0.92;
    double time_s = (double)config->file_size_bytes / (achieved * 1048576.0);
    printf("[mpi-io] Read:  mode=%d procs=%u -> %.1f MB/s, %.2f s\n",
           (int)config->mode, config->num_procs, achieved, time_s);
    return achieved;
}

double mpi_io_two_phase_time(const mpi_io_config_t *config)
{
    if (!config) return 0.0;
    double aggr_phase = (double)config->file_size_bytes /
                        (double)(config->num_aggregators > 0 ? config->num_aggregators : 1) /
                        (2000.0 * 1048576.0);
    double io_phase = (double)config->file_size_bytes /
                      (3000.0 * 1048576.0 * sqrt((double)config->num_aggregators));
    return aggr_phase + io_phase;
}

void mpi_io_configure(mpi_io_config_t *config, mpi_io_mode_t mode,
                       uint32_t num_procs, uint64_t file_size_mb)
{
    if (!config) return;
    memset(config, 0, sizeof(mpi_io_config_t));
    config->mode = mode;
    config->num_procs = num_procs;
    config->file_size_bytes = file_size_mb * 1048576ULL;
    config->request_size_bytes = 4194304;
    config->num_aggregators = num_procs / 8 > 0 ? num_procs / 8 : 1;
    config->collective_buffer_size = config->request_size_bytes * config->num_aggregators;
    config->stripe_size = 1048576;
    config->stripe_count = 4;
    config->use_hints = true;
}

void mpi_io_print_summary(const mpi_io_config_t *config)
{
    if (!config) return;
    printf("=== MPI-IO Configuration ===\n");
    printf("  Mode: %d  Procs: %u\n", (int)config->mode, config->num_procs);
    printf("  File Size: %lu MB\n", (unsigned long)(config->file_size_bytes / 1048576));
    printf("  Aggregators: %u  Stripe: %u x %lu MB\n",
           config->num_aggregators, config->stripe_count,
           (unsigned long)(config->stripe_size / 1048576));
    double wbw = mpi_io_benchmark_write(config);
    double rbw = mpi_io_benchmark_read(config);
    printf("  Est Write BW: %.1f MB/s  Read BW: %.1f MB/s\n", wbw, rbw);
    printf("  Two-Phase Time: %.3f s\n", mpi_io_two_phase_time(config));
}

void hdf5_file_init(hdf5_file_t *file, const char *filename)
{
    if (!file) return;
    memset(file, 0, sizeof(hdf5_file_t));
    if (filename) strncpy(file->filename, filename, HDF5_MAX_PATH - 1);
    file->file_open = true;
    strcpy(file->group_path, "/");
}

void hdf5_create_dataset(hdf5_file_t *file, const char *name,
                          uint32_t ndims, const uint64_t *dims, uint32_t type_size)
{
    if (!file || !name || ndims > HDF5_MAX_DIMS ||
        file->dataset_count >= 64) return;
    hdf5_dataset_t *ds = &file->datasets[file->dataset_count++];
    memset(ds, 0, sizeof(hdf5_dataset_t));
    strncpy(ds->name, name, HDF5_MAX_NAME - 1);
    ds->ndims = ndims;
    ds->total_elements = 1;
    for (uint32_t d = 0; d < ndims; d++) {
        ds->dims[d] = dims[d];
        ds->total_elements *= dims[d];
    }
    ds->data_type_size = type_size;
    ds->storage_size_bytes = ds->total_elements * type_size;
    strcpy(ds->data_type_name, "double");
    ds->compressed = false;
    ds->chunked = false;
}

void hdf5_write_hyperslab(hdf5_file_t *file, const char *ds_name,
                           const hdf5_hyperslab_t *slab, const void *data)
{
    if (!file || !ds_name || !slab || !data) return;
    printf("[hdf5] Write hyperslab: %s (%llu elements, %llu bytes)\n",
           ds_name, (unsigned long long)slab->elements, (unsigned long long)slab->bytes);
}

void hdf5_read_hyperslab(hdf5_file_t *file, const char *ds_name,
                          const hdf5_hyperslab_t *slab, void *buffer)
{
    if (!file || !ds_name || !slab) return;
    printf("[hdf5] Read hyperslab: %s (%llu elements, %llu bytes)\n",
           ds_name, (unsigned long long)slab->elements, (unsigned long long)slab->bytes);
    (void)buffer;
}

void hdf5_file_close(hdf5_file_t *file)
{
    if (!file) return;
    file->file_open = false;
    printf("[hdf5] Closed %s\n", file->filename);
}

void hdf5_print_info(const hdf5_file_t *file)
{
    if (!file) return;
    printf("=== HDF5 File: %s ===\n", file->filename);
    printf("  Datasets: %u\n", file->dataset_count);
    for (uint32_t i = 0; i < file->dataset_count; i++) {
        const hdf5_dataset_t *ds = &file->datasets[i];
        printf("  #%u: %s [", i, ds->name);
        for (uint32_t d = 0; d < ds->ndims; d++) {
            printf("%llu", (unsigned long long)ds->dims[d]);
            if (d + 1 < ds->ndims) printf("x");
        }
        printf("] %s %llu elems\n", ds->data_type_name,
               (unsigned long long)ds->total_elements);
    }
    printf("  Size: %llu bytes\n", (unsigned long long)file->file_size_bytes);
}

void hdf5_build_hyperslab(hdf5_hyperslab_t *slab, uint32_t ndims,
                           const uint64_t *start, const uint64_t *count,
                           const uint64_t *stride, const uint64_t *block)
{
    if (!slab) return;
    memset(slab, 0, sizeof(hdf5_hyperslab_t));
    slab->ndims = ndims < HDF5_MAX_DIMS ? ndims : HDF5_MAX_DIMS;
    slab->elements = 1;
    for (uint32_t d = 0; d < slab->ndims; d++) {
        slab->start[d]  = start ? start[d] : 0;
        slab->count[d]  = count ? count[d] : 1;
        slab->stride[d] = stride ? stride[d] : 1;
        slab->block[d]  = block ? block[d] : 1;
        slab->elements  *= slab->count[d] * slab->block[d];
    }
    slab->bytes = slab->elements * 8;
}

void netcdf_file_init(netcdf_file_t *file, const char *filename, bool netcdf4)
{
    if (!file) return;
    memset(file, 0, sizeof(netcdf_file_t));
    if (filename) strncpy(file->filename, filename, NETCDF_MAX_NAME - 1);
    file->is_netcdf4 = netcdf4;
    file->file_open = true;
    strcpy(file->title, "Climate Simulation Output");
    strcpy(file->institution, "HPC Center");
}

void netcdf_define_dim(netcdf_file_t *file, const char *name, uint64_t size)
{
    if (!file || !name || file->ndims >= NETCDF_MAX_DIMS) return;
    strncpy(file->dim_names[file->ndims], name, NETCDF_MAX_NAME - 1);
    file->dim_sizes[file->ndims] = size;
    file->ndims++;
}

void netcdf_define_var(netcdf_file_t *file, const char *name,
                        netcdf_type_t type, uint32_t ndims,
                        const char **dim_names)
{
    if (!file || !name || file->var_count >= NETCDF_MAX_VARS) return;
    netcdf_variable_t *var = &file->variables[file->var_count++];
    memset(var, 0, sizeof(netcdf_variable_t));
    strncpy(var->name, name, NETCDF_MAX_NAME - 1);
    var->type = type;
    var->ndims = ndims;
    var->total_elements = 1;
    for (uint32_t d = 0; d < ndims && d < NETCDF_MAX_DIMS; d++) {
        if (dim_names) strncpy(var->dim_names[d], dim_names[d], NETCDF_MAX_NAME - 1);
        var->dim_sizes[d] = file->dim_sizes[d];
        var->total_elements *= var->dim_sizes[d];
    }
    var->data_size = var->total_elements * 8;
    switch (type) {
    case NC_FLOAT: var->data_size = var->total_elements * 4; break;
    case NC_INT:   var->data_size = var->total_elements * 4; break;
    case NC_SHORT: var->data_size = var->total_elements * 2; break;
    default: break;
    }
}

void netcdf_write_var(netcdf_file_t *file, const char *name, const void *data)
{
    if (!file || !name || !data) return;
    printf("[netcdf] Write variable: %s (%llu bytes)\n",
           name, (unsigned long long)(file->var_count > 0 ? file->variables[0].data_size : 0));
}

void netcdf_read_var(const netcdf_file_t *file, const char *name, void *buffer)
{
    if (!file || !name) return;
    printf("[netcdf] Read variable: %s\n", name);
    (void)buffer;
}

void netcdf_file_close(netcdf_file_t *file)
{
    if (!file) return;
    file->file_open = false;
    printf("[netcdf] Closed %s\n", file->filename);
}

void netcdf_print_info(const netcdf_file_t *file)
{
    if (!file) return;
    printf("=== NetCDF%s File: %s ===\n", file->is_netcdf4 ? "-4" : "", file->filename);
    printf("  Title: %s\n", file->title);
    printf("  Dims: %u  Vars: %u\n", file->ndims, file->var_count);
    for (uint32_t d = 0; d < file->ndims; d++)
        printf("    %s: %llu\n", file->dim_names[d], (unsigned long long)file->dim_sizes[d]);
    for (uint32_t v = 0; v < file->var_count; v++) {
        const netcdf_variable_t *var = &file->variables[v];
        printf("  %s: type=%d dims=%u elems=%llu bytes=%llu\n",
               var->name, (int)var->type, var->ndims,
               (unsigned long long)var->total_elements,
               (unsigned long long)var->data_size);
    }
}

void storage_io_compare(const lustre_fs_t *lustre, const gpfs_fs_t *gpfs,
                         burst_buffer_t *bb, uint64_t file_size_gb)
{
    printf("========== Storage I/O Comparison (%llu GB file) ==========\n",
           (unsigned long long)file_size_gb);
    uint64_t file_size_mb = file_size_gb * 1024;
    if (lustre && lustre->mounted) {
        double lw = lustre_write_benchmark(lustre, file_size_mb,
                                            lustre->default_stripe_count, 64);
        double lr = lustre_read_benchmark(lustre, file_size_mb,
                                           lustre->default_stripe_count, 64);
        printf("  Lustre:   write=%.1f MB/s, read=%.1f MB/s\n", lw, lr);
    }
    if (gpfs && gpfs->mounted)
        printf("  GPFS:     (mounted on %s, capacity=%llu TB)\n",
               gpfs->mount_point, (unsigned long long)gpfs->total_capacity_tb);
    if (bb && bb->active) {
        double si = burst_buffer_stage_in(bb, file_size_gb);
        double so = burst_buffer_stage_out(bb, file_size_gb);
        printf("  BurstBuf: stage_in=%.2f s, stage_out=%.2f s\n", si, so);
    }
    printf("============================================================\n");
}
