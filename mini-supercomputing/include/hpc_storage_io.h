#ifndef HPC_STORAGE_IO_H
#define HPC_STORAGE_IO_H

#include <stdint.h>
#include <stdbool.h>

#define LUSTRE_MAX_OST        256
#define LUSTRE_MAX_MDT         16
#define LUSTRE_MAX_OSS         32
#define LUSTRE_MAX_STRIPE_COUNT 128
#define LUSTRE_DEFAULT_STRIPE_SIZE (1048576ULL)  /* 1 MiB */
#define LUSTRE_MAX_FILENAME    256
#define LUSTRE_MAX_MOUNT       256

#define GPFS_MAX_NSD          128
#define GPFS_MAX_POOLS         16
#define GPFS_DEFAULT_BLOCK     8388608ULL  /* 8 MiB */

#define HDF5_MAX_DIMS           8
#define HDF5_MAX_NAME         128
#define HDF5_MAX_PATH        1024

#define NETCDF_MAX_DIMS        32
#define NETCDF_MAX_VARS        64
#define NETCDF_MAX_NAME       128
#define NETCDF_MAX_ATTS        16

#define BURST_BUFFER_DEFAULT_CAPACITY_TB  10.0
#define MPI_IO_MAX_AGGREGATORS            64

typedef enum {
    STRIPE_POLICY_COUNT,
    STRIPE_POLICY_SIZE,
    STRIPE_POLICY_BOTH,
    STRIPE_POLICY_AUTO
} lustre_stripe_policy_t;

typedef struct {
    uint32_t    index;
    uint64_t    capacity_tb;
    double      bandwidth_mbs;
    char        server[LUSTRE_MAX_FILENAME];
    bool        online;
    bool        degraded;
    bool        in_recovery;
} lustre_ost_t;

typedef struct {
    uint32_t    index;
    uint64_t    capacity_tb;
    double      bandwidth_mbs;
    char        server[LUSTRE_MAX_FILENAME];
    bool        online;
    uint64_t    files_count;
    double      iops;
} lustre_mdt_t;

typedef struct {
    char                        mount_point[LUSTRE_MAX_MOUNT];
    char                        fs_name[LUSTRE_MAX_FILENAME];
    lustre_ost_t                ost[LUSTRE_MAX_OST];
    uint32_t                    ost_count;
    lustre_mdt_t                mdt[LUSTRE_MAX_MDT];
    uint32_t                    mdt_count;
    lustre_stripe_policy_t      default_policy;
    uint64_t                    default_stripe_size;
    uint32_t                    default_stripe_count;
    uint64_t                    total_capacity_tb;
    double                      aggregate_read_bw_mbs;
    double                      aggregate_write_bw_mbs;
    bool                        mounted;
    bool                        quota_enabled;
    uint64_t                    block_size;
} lustre_fs_t;

typedef struct {
    uint64_t    stripe_size;
    uint32_t    stripe_count;
    uint32_t    starting_ost;
    uint32_t    ost_indices[LUSTRE_MAX_STRIPE_COUNT];
    uint32_t    ost_count;
    bool        lmv_foreign;
} lustre_stripe_info_t;

typedef struct {
    uint32_t                nsd_index;
    char                    nsd_name[LUSTRE_MAX_FILENAME];
    char                    server[LUSTRE_MAX_FILENAME];
    uint64_t                capacity_tb;
    bool                    online;
    uint64_t                block_size;
    uint64_t                pool_id;
    bool                    is_metadata;
} gpfs_nsd_t;

typedef struct {
    char            fs_name[LUSTRE_MAX_FILENAME];
    char            mount_point[LUSTRE_MAX_MOUNT];
    gpfs_nsd_t      nsds[GPFS_MAX_NSD];
    uint32_t        nsd_count;
    uint64_t        block_size;
    uint32_t        replication_factor;
    uint32_t        data_replicas;
    uint32_t        metadata_replicas;
    bool            mounted;
    bool            afm_enabled;
    bool            compression_enabled;
    uint64_t        inode_count;
    uint64_t        total_capacity_tb;
} gpfs_fs_t;

typedef struct {
    uint64_t        capacity_tb;
    uint64_t        used_tb;
    double          write_bw_gbs;
    double          read_bw_gbs;
    uint64_t        num_nvme_devices;
    double          endurance_dwpd;
    bool            active;
    bool            draining;
    char            mount_point[LUSTRE_MAX_MOUNT];
} burst_buffer_t;

typedef enum {
    MPI_IO_INDEPENDENT,
    MPI_IO_COLLECTIVE,
    MPI_IO_TWO_PHASE,
    MPI_IO_NONCONTIGUOUS,
    MPI_IO_SHARED_FILE,
    MPI_IO_SIEVE
} mpi_io_mode_t;

typedef struct {
    mpi_io_mode_t   mode;
    uint64_t        file_size_bytes;
    uint64_t        request_size_bytes;
    uint32_t        num_aggregators;
    uint64_t        collective_buffer_size;
    uint64_t        stripe_size;
    uint32_t        stripe_count;
    uint64_t        bytes_read;
    uint64_t        bytes_written;
    double          read_time_s;
    double          write_time_s;
    double          read_bw_mbs;
    double          write_bw_mbs;
    uint32_t        num_procs;
    bool            nonblocking;
    bool            use_hints;
} mpi_io_config_t;

typedef struct {
    char            name[HDF5_MAX_NAME];
    uint32_t        ndims;
    uint64_t        dims[HDF5_MAX_DIMS];
    uint64_t        total_elements;
    uint32_t        data_type_size;
    char            data_type_name[16];
    uint64_t        storage_size_bytes;
    bool            compressed;
    uint32_t        compression_level;
    bool            chunked;
    uint64_t        chunk_dims[HDF5_MAX_DIMS];
} hdf5_dataset_t;

typedef struct {
    uint64_t        start[HDF5_MAX_DIMS];
    uint64_t        count[HDF5_MAX_DIMS];
    uint64_t        stride[HDF5_MAX_DIMS];
    uint64_t        block[HDF5_MAX_DIMS];
    uint32_t        ndims;
    uint64_t        elements;
    uint64_t        bytes;
} hdf5_hyperslab_t;

typedef struct {
    char            filename[HDF5_MAX_PATH];
    hdf5_dataset_t  datasets[64];
    uint32_t        dataset_count;
    char            group_path[HDF5_MAX_PATH];
    uint32_t        num_groups;
    bool            file_open;
    uint64_t        file_size_bytes;
} hdf5_file_t;

typedef enum {
    NC_BYTE,
    NC_CHAR,
    NC_SHORT,
    NC_INT,
    NC_FLOAT,
    NC_DOUBLE,
    NC_INT64,
    NC_UBYTE,
    NC_USHORT,
    NC_UINT,
    NC_UINT64,
    NC_STRING
} netcdf_type_t;

typedef struct {
    char            name[NETCDF_MAX_NAME];
    netcdf_type_t   type;
    uint32_t        ndims;
    uint64_t        dim_sizes[NETCDF_MAX_DIMS];
    char            dim_names[NETCDF_MAX_DIMS][NETCDF_MAX_NAME];
    uint64_t        total_elements;
    void           *data;
    uint64_t        data_size;
    bool            has_missing_value;
    double          missing_value;
    char            units[NETCDF_MAX_NAME];
    char            long_name[NETCDF_MAX_NAME];
    double          scale_factor;
    double          add_offset;
} netcdf_variable_t;

typedef struct {
    char                filename[NETCDF_MAX_NAME];
    uint32_t            ndims;
    uint64_t            dim_sizes[NETCDF_MAX_DIMS];
    char                dim_names[NETCDF_MAX_DIMS][NETCDF_MAX_NAME];
    netcdf_variable_t   variables[NETCDF_MAX_VARS];
    uint32_t            var_count;
    bool                file_open;
    bool                is_netcdf4;
    char                title[256];
    char                institution[128];
    char                source[128];
} netcdf_file_t;

void    lustre_init(lustre_fs_t *fs, const char *name, const char *mount);
void    lustre_add_ost(lustre_fs_t *fs, uint64_t capacity_tb, double bw_mbs,
                       const char *server);
void    lustre_add_mdt(lustre_fs_t *fs, uint64_t capacity_tb, double bw_mbs,
                       const char *server);
bool    lustre_mount(lustre_fs_t *fs);
bool    lustre_unmount(lustre_fs_t *fs);
void    lustre_set_stripe(lustre_fs_t *fs, const char *path,
                          uint64_t stripe_size, uint32_t stripe_count);
void    lustre_get_stripe(lustre_fs_t *fs, const char *path,
                          lustre_stripe_info_t *info);
double  lustre_write_benchmark(const lustre_fs_t *fs, uint64_t file_size,
                                uint32_t stripe_count, uint32_t num_clients);
double  lustre_read_benchmark(const lustre_fs_t *fs, uint64_t file_size,
                               uint32_t stripe_count, uint32_t num_clients);
void    lustre_print_info(const lustre_fs_t *fs);
double  lustre_optimal_stripe_size(uint64_t file_size, uint32_t ost_count);

void    gpfs_init(gpfs_fs_t *fs, const char *name, const char *mount);
void    gpfs_add_nsd(gpfs_fs_t *fs, uint64_t capacity_tb, const char *server,
                     bool is_metadata);
bool    gpfs_mount(gpfs_fs_t *fs);
void    gpfs_print_info(const gpfs_fs_t *fs);

void    burst_buffer_init(burst_buffer_t *bb, uint64_t capacity_tb, uint64_t num_nvme);
double  burst_buffer_stage_in(burst_buffer_t *bb, uint64_t data_size_gb);
double  burst_buffer_stage_out(burst_buffer_t *bb, uint64_t data_size_gb);
void    burst_buffer_print_info(const burst_buffer_t *bb);

double  mpi_io_benchmark_write(const mpi_io_config_t *config);
double  mpi_io_benchmark_read(const mpi_io_config_t *config);
double  mpi_io_two_phase_time(const mpi_io_config_t *config);
void    mpi_io_configure(mpi_io_config_t *config, mpi_io_mode_t mode,
                         uint32_t num_procs, uint64_t file_size_mb);
void    mpi_io_print_summary(const mpi_io_config_t *config);

void    hdf5_file_init(hdf5_file_t *file, const char *filename);
void    hdf5_create_dataset(hdf5_file_t *file, const char *name,
                            uint32_t ndims, const uint64_t *dims, uint32_t type_size);
void    hdf5_write_hyperslab(hdf5_file_t *file, const char *ds_name,
                             const hdf5_hyperslab_t *slab, const void *data);
void    hdf5_read_hyperslab(hdf5_file_t *file, const char *ds_name,
                            const hdf5_hyperslab_t *slab, void *buffer);
void    hdf5_file_close(hdf5_file_t *file);
void    hdf5_print_info(const hdf5_file_t *file);
void    hdf5_build_hyperslab(hdf5_hyperslab_t *slab, uint32_t ndims,
                             const uint64_t *start, const uint64_t *count,
                             const uint64_t *stride, const uint64_t *block);

void    netcdf_file_init(netcdf_file_t *file, const char *filename, bool netcdf4);
void    netcdf_define_dim(netcdf_file_t *file, const char *name, uint64_t size);
void    netcdf_define_var(netcdf_file_t *file, const char *name,
                          netcdf_type_t type, uint32_t ndims,
                          const char **dim_names);
void    netcdf_write_var(netcdf_file_t *file, const char *name, const void *data);
void    netcdf_read_var(const netcdf_file_t *file, const char *name, void *buffer);
void    netcdf_file_close(netcdf_file_t *file);
void    netcdf_print_info(const netcdf_file_t *file);

void    storage_io_compare(const lustre_fs_t *lustre, const gpfs_fs_t *gpfs,
                           burst_buffer_t *bb, uint64_t file_size_gb);

#endif
