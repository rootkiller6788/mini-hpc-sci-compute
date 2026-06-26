#ifndef HPC_IO_HDF5_H
#define HPC_IO_HDF5_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
   HPC I/O — HDF5: hierarchical data model (file→group→dataset)
   ======================================================================== */

#define H5IO_MAX_DIMS       8
#define H5IO_MAX_NAME       1024
#define H5IO_MAX_GROUPS     256
#define H5IO_MAX_DATASETS   1024
#define H5IO_MAX_ATTRS      128
#define H5IO_MAX_CHUNK_DIMS 8

/* ------------------------------------------------------------------------
   HDF5 datatype abstraction
   ------------------------------------------------------------------------ */
typedef enum {
    H5IO_DTYPE_INT8,
    H5IO_DTYPE_INT16,
    H5IO_DTYPE_INT32,
    H5IO_DTYPE_INT64,
    H5IO_DTYPE_UINT8,
    H5IO_DTYPE_UINT16,
    H5IO_DTYPE_UINT32,
    H5IO_DTYPE_UINT64,
    H5IO_DTYPE_FLOAT32,
    H5IO_DTYPE_FLOAT64,
    H5IO_DTYPE_STRING,
    H5IO_DTYPE_COMPOUND
} h5io_dtype_t;

/* ------------------------------------------------------------------------
   Compression filter type
   ------------------------------------------------------------------------ */
typedef enum {
    H5IO_COMPRESS_NONE,
    H5IO_COMPRESS_ZLIB,
    H5IO_COMPRESS_SZIP,
    H5IO_COMPRESS_LZF,
    H5IO_COMPRESS_BLOSC
} h5io_compress_t;

/* ------------------------------------------------------------------------
   Dataset description — shape (multi-dim), datatype, chunked storage
   ------------------------------------------------------------------------ */
typedef struct {
    char         name[H5IO_MAX_NAME];
    h5io_dtype_t dtype;
    uint8_t      ndims;
    uint64_t     dims[H5IO_MAX_DIMS];
    uint64_t     maxdims[H5IO_MAX_DIMS];

    bool         chunked;
    uint64_t     chunk_dims[H5IO_MAX_CHUNK_DIMS];

    h5io_compress_t compression;
    uint32_t     compression_level;
    bool         shuffle;
    bool         checksum;

    bool         collective_io;
    bool         fill_value_set;
    double       fill_value;

    void        *data;
    size_t       data_size;
} h5io_dataset_t;

/* ------------------------------------------------------------------------
   Hyperslab: partial I/O (select subregion)
   ------------------------------------------------------------------------ */
typedef struct {
    uint8_t   ndims;
    uint64_t  offset[H5IO_MAX_DIMS];
    uint64_t  count[H5IO_MAX_DIMS];
    uint64_t  stride[H5IO_MAX_DIMS];
    uint64_t  block[H5IO_MAX_DIMS];
} h5io_hyperslab_t;

/* ------------------------------------------------------------------------
   Group descriptor
   ------------------------------------------------------------------------ */
typedef struct {
    char   name[H5IO_MAX_NAME];
    void  *child_groups[H5IO_MAX_GROUPS];
    uint32_t child_group_count;
    void  *datasets[H5IO_MAX_DATASETS];
    uint32_t dataset_count;
} h5io_group_t;

/* ------------------------------------------------------------------------
   Attribute descriptor
   ------------------------------------------------------------------------ */
typedef struct {
    char         name[H5IO_MAX_NAME];
    h5io_dtype_t dtype;
    size_t       size;
    void        *data;
} h5io_attr_t;

/* ------------------------------------------------------------------------
   HDF5 file handle
   ------------------------------------------------------------------------ */
typedef struct {
    char     filename[H5IO_MAX_NAME];
    char     mode[4];
    bool     use_mpi;

    h5io_group_t *root;
    h5io_group_t *current;

    bool     is_open;
    void    *native_handle;
} h5io_file_t;

/* ------------------------------------------------------------------------
   File I/O API
   ------------------------------------------------------------------------ */
int  h5io_open(h5io_file_t *file, const char *path, const char *mode);
int  h5io_open_parallel(h5io_file_t *file, const char *path,
                        const char *mode, void *mpi_comm);
int  h5io_close(h5io_file_t *file);

/* Group operations */
int  h5io_create_group(h5io_file_t *file, const char *name);
int  h5io_open_group(h5io_file_t *file, const char *name);

/* Dataset: shape (multi-dim), datatype, chunked storage */
int  h5io_create_dataset(h5io_file_t *file, h5io_dataset_t *ds);
int  h5io_write_dataset(h5io_file_t *file, const char *name,
                        const void *data);
int  h5io_read_dataset(h5io_file_t *file, const char *name, void *data);

/* Hyperslab: partial I/O (select subregion) */
int  h5io_write_hyperslab(h5io_file_t *file, const char *name,
                          const h5io_hyperslab_t *slab, const void *data);
int  h5io_read_hyperslab(h5io_file_t *file, const char *name,
                         const h5io_hyperslab_t *slab, void *data);

/* Collective I/O (MPI-IO backing in HDF5) */
int  h5io_set_collective(h5io_file_t *file, const char *ds_name,
                         bool collective);

/* Filters: compression (zlib/deflate, szip), shuffle, checksum */
int  h5io_set_compression(h5io_dataset_t *ds, h5io_compress_t comp,
                          uint32_t level);
int  h5io_set_shuffle(h5io_dataset_t *ds, bool enabled);
int  h5io_set_checksum(h5io_dataset_t *ds, bool enabled);

/* Attributes */
int  h5io_set_attr(h5io_file_t *file, const char *obj_name,
                   h5io_attr_t *attr);
int  h5io_get_attr(h5io_file_t *file, const char *obj_name,
                   const char *attr_name, void *data);

/* Utility */
void h5io_dataset_init(h5io_dataset_t *ds);
void h5io_hyperslab_init(h5io_hyperslab_t *slab, uint8_t ndims);
const char *h5io_dtype_name(h5io_dtype_t dt);
size_t h5io_dtype_size(h5io_dtype_t dt);

/* ========================================================================
   NetCDF (CF conventions): dimensions, variables, attributes, gridded data
   ======================================================================== */

#define NC_MAX_NAME     256
#define NC_MAX_DIMS     8
#define NC_MAX_VARS     512
#define NC_MAX_ATTRS    256
#define NC_MAX_STRING   1024

typedef enum {
    NC_DTYPE_INT8,
    NC_DTYPE_INT16,
    NC_DTYPE_INT32,
    NC_DTYPE_INT64,
    NC_DTYPE_UINT8,
    NC_DTYPE_UINT16,
    NC_DTYPE_UINT32,
    NC_DTYPE_UINT64,
    NC_DTYPE_FLOAT32,
    NC_DTYPE_FLOAT64,
    NC_DTYPE_STRING
} nc_dtype_t;

/* Dimension descriptor */
typedef struct {
    char     name[NC_MAX_NAME];
    uint64_t size;
    bool     unlimited;
} nc_dim_t;

/* Variable descriptor */
typedef struct {
    char       name[NC_MAX_NAME];
    nc_dtype_t dtype;
    uint8_t    ndims;
    char       dim_names[NC_MAX_DIMS][NC_MAX_NAME];
    uint64_t   shape[NC_MAX_DIMS];

    nc_dtype_t chunk_dtype;
    uint64_t   chunk_shape[NC_MAX_DIMS];
    bool       chunked;

    int        deflate_level;
    bool       shuffle;

    bool       collective_io;

    h5io_attr_t attrs[NC_MAX_ATTRS];
    uint32_t    attr_count;
} nc_var_t;

/* NetCDF file handle */
typedef struct {
    char    filename[NC_MAX_NAME];
    bool    is_open;
    bool    parallel;

    nc_dim_t dims[NC_MAX_DIMS];
    uint32_t dim_count;

    nc_var_t vars[NC_MAX_VARS];
    uint32_t var_count;

    h5io_attr_t global_attrs[NC_MAX_ATTRS];
    uint32_t    global_attr_count;
} nc_file_t;

int  nc_open(nc_file_t *nc, const char *path, const char *mode);
int  nc_open_parallel(nc_file_t *nc, const char *path,
                      const char *mode, void *mpi_comm);
int  nc_close(nc_file_t *nc);

int  nc_def_dim(nc_file_t *nc, const char *name, uint64_t size,
                bool unlimited);
int  nc_def_var(nc_file_t *nc, nc_var_t *var);
int  nc_put_var(nc_file_t *nc, const char *name, const void *data);
int  nc_get_var(nc_file_t *nc, const char *name, void *data);

int  nc_put_att(nc_file_t *nc, const char *var_name,
               h5io_attr_t *attr);
int  nc_get_att(nc_file_t *nc, const char *var_name,
               const char *attr_name, void *data);
int  nc_put_global_att(nc_file_t *nc, h5io_attr_t *attr);

void nc_var_init(nc_var_t *var);
const char *nc_dtype_name(nc_dtype_t dt);
size_t nc_dtype_size(nc_dtype_t dt);

/* Parallel pNetCDF: MPI-IO based */
int  nc_set_collective(nc_file_t *nc, bool collective);
int  nc_put_vara(nc_file_t *nc, const char *name,
                 const uint64_t *start, const uint64_t *count,
                 const void *data);
int  nc_get_vara(nc_file_t *nc, const char *name,
                 const uint64_t *start, const uint64_t *count,
                 void *data);

#ifdef __cplusplus
}
#endif

#endif /* HPC_IO_HDF5_H */
