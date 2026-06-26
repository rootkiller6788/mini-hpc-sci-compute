#include "hpc_storage_io.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

static void demo_lustre_config(void);
static void demo_gpfs_config(void);
static void demo_burst_buffer_workflow(void);
static void demo_mpi_io_patterns(void);
static void demo_hdf5_workflow(void);
static void demo_netcdf_climate(void);
static void demo_stripe_analysis(void);
static void demo_full_storage_comparison(void);

int main(void)
{
    printf("\n");
    printf("  mini-supercomputing -- HPC Storage & I/O Demo\n");
    printf("  ================================================\n\n");

    demo_lustre_config();
    demo_gpfs_config();
    demo_burst_buffer_workflow();
    demo_mpi_io_patterns();
    demo_hdf5_workflow();
    demo_netcdf_climate();
    demo_stripe_analysis();
    demo_full_storage_comparison();

    printf("\n  Storage & I/O demo complete.\n\n");
    return 0;
}

static void demo_lustre_config(void)
{
    printf("--- Lustre Parallel File System ---\n\n");

    lustre_fs_t fs;
    lustre_init(&fs, "scratch", "/lustre/scratch");

    lustre_add_mdt(&fs, 2, 2000.0, "mds01");
    lustre_add_mdt(&fs, 2, 2000.0, "mds02");

    for (int i = 1; i <= 40; i++) {
        char server[32];
        snprintf(server, sizeof(server), "oss%02d", i);
        lustre_add_ost(&fs, 50, 250.0, server);
    }

    lustre_mount(&fs);

    lustre_set_stripe(&fs, "/lustre/scratch/project_a",
                       4194304ULL, 8);
    lustre_set_stripe(&fs, "/lustre/scratch/project_b",
                       16777216ULL, 16);

    lustre_print_info(&fs);

    printf("\n  Stripe info for project_a:\n");
    lustre_stripe_info_t info_a, info_b;
    lustre_get_stripe(&fs, "/lustre/scratch/project_a", &info_a);
    printf("    stripe_size=%lu MB  stripe_count=%u  on %u OSTs\n",
           (unsigned long)(info_a.stripe_size / 1048576),
           info_a.stripe_count, info_a.ost_count);

    lustre_get_stripe(&fs, "/lustre/scratch/project_b", &info_b);
    printf("    stripe_size=%lu MB  stripe_count=%u  on %u OSTs\n",
           (unsigned long)(info_b.stripe_size / 1048576),
           info_b.stripe_count, info_b.ost_count);

    printf("\n  I/O Benchmarks:\n");
    uint64_t test_sizes_mb[] = { 100, 1000, 10000, 100000 };
    uint32_t stripe_counts[] = { 1, 4, 8, 20 };
    for (int s = 0; s < 4; s++) {
        for (int f = 0; f < 4; f++) {
            double w_bw = lustre_write_benchmark(&fs, test_sizes_mb[f],
                                                  stripe_counts[s], 16);
            double r_bw = lustre_read_benchmark(&fs, test_sizes_mb[f],
                                                 stripe_counts[s], 16);
            double opt = lustre_optimal_stripe_size(test_sizes_mb[f] * 1048576,
                                                     stripe_counts[s]);
            printf("    %6lu MB %2u stripes:  write=%8.1f MB/s  read=%8.1f MB/s  "
                   "optimal_stripe=%.1f MB\n",
                   (unsigned long)test_sizes_mb[f], stripe_counts[s],
                   w_bw, r_bw, opt / 1048576.0);
        }
        printf("\n");
    }

    lustre_unmount(&fs);
    printf("\n");
}

static void demo_gpfs_config(void)
{
    printf("--- GPFS / Spectrum Scale ---\n\n");

    gpfs_fs_t fs;
    gpfs_init(&fs, "project", "/gpfs/project");

    gpfs_add_nsd(&fs, 100, "nsd-server01", true);
    gpfs_add_nsd(&fs, 100, "nsd-server02", true);

    for (int i = 1; i <= 16; i++) {
        char server[64];
        snprintf(server, sizeof(server), "nsd-data%02d", i);
        gpfs_add_nsd(&fs, 200, server, false);
    }

    fs.afm_enabled = true;
    fs.compression_enabled = true;
    fs.replication_factor = 3;
    fs.data_replicas = 2;
    fs.metadata_replicas = 3;

    gpfs_mount(&fs);
    gpfs_print_info(&fs);
    printf("\n");
}

static void demo_burst_buffer_workflow(void)
{
    printf("--- Burst Buffer Workflow ---\n\n");

    burst_buffer_t bb;
    burst_buffer_init(&bb, 100, 48);

    burst_buffer_print_info(&bb);

    printf("\n  Checkpoint workflow (1 TB):\n");
    for (int cycle = 1; cycle <= 5; cycle++) {
        printf("    Cycle %d: ", cycle);
        burst_buffer_stage_in(&bb, 200);
        printf("    Cycle %d: ", cycle);
        burst_buffer_stage_out(&bb, 200);
    }

    printf("\n  Draining burst buffer...\n");
    bb.draining = true;
    for (int i = 0; i < 3; i++)
        burst_buffer_stage_out(&bb, 100);
    bb.draining = false;

    burst_buffer_print_info(&bb);
    printf("\n");
}

static void demo_mpi_io_patterns(void)
{
    printf("--- MPI-IO Patterns ---\n\n");

    const mpi_io_mode_t modes[] = {
        MPI_IO_INDEPENDENT,
        MPI_IO_COLLECTIVE,
        MPI_IO_TWO_PHASE,
        MPI_IO_NONCONTIGUOUS,
        MPI_IO_SHARED_FILE
    };
    const char *mode_names[] = {
        "Independent",
        "Collective",
        "Two-Phase",
        "Noncontiguous",
        "Shared File"
    };
    const uint32_t proc_scales[] = { 16, 64, 256, 1024 };
    const uint64_t file_sizes_mb[] = { 100, 1000, 10000 };

    printf("  Mode            | Procs | File Size | Write BW    | Read BW    "
           "| 2-Phase Time\n");
    printf("  %-15s-+-%s-%s-%s-%s-%s\n",
           "-----------------", "------", "----------",
           "-----------", "----------", "------------");

    for (int m = 0; m < 5; m++) {
        for (int p = 0; p < 4; p++) {
            for (int f = 0; f < 3; f++) {
                mpi_io_config_t cfg;
                mpi_io_configure(&cfg, modes[m], proc_scales[p], file_sizes_mb[f]);

                cfg.stripe_count  = modes[m] == MPI_IO_COLLECTIVE ? 16 :
                                    modes[m] == MPI_IO_TWO_PHASE  ? 16 : 4;
                cfg.num_aggregators = cfg.num_procs / 4;
                if (cfg.num_aggregators < 2) cfg.num_aggregators = 2;

                double wbw = mpi_io_benchmark_write(&cfg);
                double rbw = mpi_io_benchmark_read(&cfg);
                double tp_time = mpi_io_two_phase_time(&cfg);

                printf("  %-15s | %5u | %8lu MB | %9.1f MB/s | %9.1f MB/s | %10.2f s\n",
                       mode_names[m], proc_scales[p],
                       (unsigned long)file_sizes_mb[f],
                       wbw, rbw, tp_time);
            }
        }
    }
    printf("\n");

    printf("  Detailed MPI-IO config with 256 procs, 10 GB file:\n");
    mpi_io_config_t cfg;
    mpi_io_configure(&cfg, MPI_IO_COLLECTIVE, 256, 10240);
    mpi_io_print_summary(&cfg);
    printf("\n");
}

static void demo_hdf5_workflow(void)
{
    printf("--- HDF5 Workflow ---\n\n");

    hdf5_file_t file;
    hdf5_file_init(&file, "simulation_output.h5");

    uint64_t dims_3d[] = { 1024, 1024, 512 };
    uint64_t dims_2d[] = { 2048, 2048 };
    uint64_t dims_1d[] = { 1000000 };

    hdf5_create_dataset(&file, "temperature",   3, dims_3d, 8);
    hdf5_create_dataset(&file, "pressure",      3, dims_3d, 8);
    hdf5_create_dataset(&file, "velocity_x",    3, dims_3d, 8);
    hdf5_create_dataset(&file, "velocity_y",    3, dims_3d, 8);
    hdf5_create_dataset(&file, "velocity_z",    3, dims_3d, 8);
    hdf5_create_dataset(&file, "surface_data",  2, dims_2d, 4);
    hdf5_create_dataset(&file, "time_series",   1, dims_1d, 8);
    hdf5_create_dataset(&file, "metadata",      1, dims_1d, 4);

    hdf5_print_info(&file);

    hdf5_hyperslab_t slab;
    uint64_t start[] = { 0, 0, 0 };
    uint64_t count[] = { 512, 512, 256 };
    uint64_t stride[] = { 1, 1, 1 };
    uint64_t block[] = { 1, 1, 1 };
    hdf5_build_hyperslab(&slab, 3, start, count, stride, block);

    printf("\n  Hyperslab for temperature:\n");
    printf("    start=[%llu,%llu,%llu] count=[%llu,%llu,%llu] "
           "elements=%llu bytes=%llu\n",
           (unsigned long long)slab.start[0],
           (unsigned long long)slab.start[1],
           (unsigned long long)slab.start[2],
           (unsigned long long)slab.count[0],
           (unsigned long long)slab.count[1],
           (unsigned long long)slab.count[2],
           (unsigned long long)slab.elements,
           (unsigned long long)slab.bytes);

    char test_data[1024];
    hdf5_write_hyperslab(&file, "temperature", &slab, test_data);
    hdf5_read_hyperslab(&file, "temperature", &slab, test_data);

    uint64_t start2[] = { 256, 256, 0 };
    uint64_t count2[] = { 128, 128, 256 };
    hdf5_build_hyperslab(&slab, 3, start2, count2, stride, block);
    printf("  Second hyperslab: start=[%llu,%llu,%llu] count=[%llu,%llu,%llu] "
           "elements=%llu\n",
           (unsigned long long)slab.start[0],
           (unsigned long long)slab.start[1],
           (unsigned long long)slab.start[2],
           (unsigned long long)slab.count[0],
           (unsigned long long)slab.count[1],
           (unsigned long long)slab.count[2],
           (unsigned long long)slab.elements);

    printf("\n  File size by dataset:\n");
    for (uint32_t i = 0; i < file.dataset_count; i++) {
        const hdf5_dataset_t *ds = &file.datasets[i];
        double gb = (double)ds->storage_size_bytes / 1e9;
        printf("    %-16s [", ds->name);
        for (uint32_t d = 0; d < ds->ndims; d++) {
            printf("%llu", (unsigned long long)ds->dims[d]);
            if (d + 1 < ds->ndims) printf("x");
        }
        printf("] %.3f GB\n", gb);
    }

    file.file_size_bytes = 0;
    for (uint32_t i = 0; i < file.dataset_count; i++)
        file.file_size_bytes += file.datasets[i].storage_size_bytes;
    printf("\n  Total HDF5 size: %.3f GB\n", (double)file.file_size_bytes / 1e9);

    hdf5_file_close(&file);
    printf("\n");
}

static void demo_netcdf_climate(void)
{
    printf("--- NetCDF Climate Data ---\n\n");

    netcdf_file_t nc;
    netcdf_file_init(&nc, "climate_rcp85_2050.nc", true);
    strcpy(nc.title, "CMIP6 RCP8.5 Global Climate Projection");
    strcpy(nc.institution, "National Climate Center");
    strcpy(nc.source, "CESM 2.1.3");

    const int lat_size = 360;
    const int lon_size = 720;
    const int time_size = 1200;
    const int lev_size = 32;

    netcdf_define_dim(&nc, "time",  time_size);
    netcdf_define_dim(&nc, "level", lev_size);
    netcdf_define_dim(&nc, "lat",   lat_size);
    netcdf_define_dim(&nc, "lon",   lon_size);

    const char *tdims3[] = { "time", "lat", "lon" };
    const char *tdims4[] = { "time", "level", "lat", "lon" };

    netcdf_define_var(&nc, "tas",     NC_FLOAT,  3, tdims3);
    netcdf_define_var(&nc, "pr",      NC_FLOAT,  3, tdims3);
    netcdf_define_var(&nc, "psl",     NC_FLOAT,  3, tdims3);
    netcdf_define_var(&nc, "ta",      NC_FLOAT,  4, tdims4);
    netcdf_define_var(&nc, "ua",      NC_FLOAT,  4, tdims4);
    netcdf_define_var(&nc, "va",      NC_FLOAT,  4, tdims4);
    netcdf_define_var(&nc, "hus",     NC_FLOAT,  4, tdims4);
    netcdf_define_var(&nc, "clt",     NC_FLOAT,  3, tdims3);

    strcpy(nc.variables[0].long_name, "Near-Surface Air Temperature");
    strcpy(nc.variables[0].units, "K");
    nc.variables[0].has_missing_value = true;
    nc.variables[0].missing_value = 1e20;
    nc.variables[0].scale_factor = 1.0;
    nc.variables[0].add_offset = 0.0;

    strcpy(nc.variables[1].long_name, "Precipitation");
    strcpy(nc.variables[1].units, "kg m-2 s-1");

    strcpy(nc.variables[3].long_name, "Air Temperature");
    strcpy(nc.variables[3].units, "K");

    netcdf_print_info(&nc);

    printf("\n  Data volume by variable:\n");
    uint64_t total_bytes = 0;
    for (uint32_t v = 0; v < nc.var_count; v++) {
        const netcdf_variable_t *var = &nc.variables[v];
        double gb = (double)var->data_size / 1e9;
        total_bytes += var->data_size;
        printf("    %-6s type=%d dims=%u elems=%llu size=%.3f GB\n",
               var->name, (int)var->type, var->ndims,
               (unsigned long long)var->total_elements, gb);
    }
    printf("    Total: %.3f GB\n", (double)total_bytes / 1e9);

    printf("\n  Dimensions:\n");
    for (uint32_t d = 0; d < nc.ndims; d++)
        printf("    %s = %llu\n", nc.dim_names[d],
               (unsigned long long)nc.dim_sizes[d]);

    nc.file_open = false;
    printf("\n");
}

static void demo_stripe_analysis(void)
{
    printf("--- Stripe Configuration Analysis ---\n\n");

    printf("  File Size  |  OST Cnt | Stripe Cnt | Optimal Stripe | "
           "Expected BW\n");
    printf("  %-10s-+-%s-%s-%s-%s\n",
           "-----------", "--------", "----------",
           "--------------", "------------");

    uint64_t file_sizes[] = {
        1048576, 10485760, 104857600, 1073741824, 10737418240, 107374182400
    };
    const char *fs_labels[] = { "1 MB", "10 MB", "100 MB", "1 GB", "10 GB", "100 GB" };
    uint32_t ost_counts[] = { 4, 8, 16, 32, 64 };

    for (int f = 0; f < 6; f++) {
        for (int o = 0; o < 5; o++) {
            double opt = lustre_optimal_stripe_size(file_sizes[f], ost_counts[o]);
            uint32_t sc = ost_counts[o] < 2 ? 1 :
                          ost_counts[o] < 8 ? 4 :
                          ost_counts[o] < 32 ? 8 : 16;
            double est_bw = ost_counts[o] * 200.0 * sqrt((double)sc);
            printf("  %-10s |  %7u | %9u | %12.1f MB | %10.1f MB/s\n",
                   fs_labels[f], ost_counts[o], sc,
                   opt / 1048576.0, est_bw);
        }
    }
    printf("\n");
}

static void demo_full_storage_comparison(void)
{
    printf("--- Full Storage Stack Comparison ---\n\n");

    lustre_fs_t lfs;
    lustre_init(&lfs, "scratch", "/lustre/scratch");
    for (int i = 0; i < 32; i++) {
        char srv[32];
        snprintf(srv, sizeof(srv), "oss%02d", i + 1);
        lustre_add_ost(&lfs, 100, 500.0, srv);
    }
    lustre_add_mdt(&lfs, 2, 2000.0, "mds01");
    lustre_add_mdt(&lfs, 2, 2000.0, "mds02");
    lustre_mount(&lfs);
    lustre_set_stripe(&lfs, "/lustre/scratch", 4194304ULL, 8);

    gpfs_fs_t gfs;
    gpfs_init(&gfs, "project", "/gpfs/project");
    for (int i = 0; i < 8; i++) {
        char srv[64];
        snprintf(srv, sizeof(srv), "nsd-data%02d", i + 1);
        gpfs_add_nsd(&gfs, 250, srv, false);
    }
    gpfs_add_nsd(&gfs, 100, "nsd-md1", true);
    gpfs_mount(&gfs);

    burst_buffer_t bb;
    burst_buffer_init(&bb, 80, 64);

    printf("  File size: 100 GB\n\n");
    storage_io_compare(&lfs, &gfs, &bb, 100);

    printf("\n  File size: 1 TB\n\n");
    storage_io_compare(&lfs, &gfs, &bb, 1000);

    printf("\n  Summary:\n");
    printf("    Lustre:  %lu TB, %.1f GB/s aggregate\n",
           (unsigned long)lfs.total_capacity_tb,
           lfs.aggregate_read_bw_mbs / 1000.0);
    printf("    GPFS:    %lu TB, %u NSDs\n",
           (unsigned long)gfs.total_capacity_tb, gfs.nsd_count);
    printf("    BurstBuf:%lu TB, %lu NVMe, %.1f GB/s write\n",
           (unsigned long)bb.capacity_tb,
           (unsigned long)bb.num_nvme_devices, bb.write_bw_gbs);

    lustre_unmount(&lfs);
    printf("\n");
}
