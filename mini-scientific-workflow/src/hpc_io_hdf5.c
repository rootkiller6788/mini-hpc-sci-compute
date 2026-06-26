#include "hpc_io_hdf5.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define h5io_pack __declspec(align(1))
#else
#define h5io_pack __attribute__((packed))
#endif

static const char *g_dtype_names[] = {
    "int8",  "int16",  "int32",  "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float32", "float64", "string", "compound"
};

static const size_t g_dtype_sizes[] = {
    1, 2, 4, 8,
    1, 2, 4, 8,
    4, 8, 0, 0
};

static const char *g_compress_names[] = {
    "none", "zlib", "szip", "lzf", "blosc"
};

static const char *g_nc_dtype_names[] = {
    "byte", "short", "int", "int64",
    "ubyte", "ushort", "uint", "uint64",
    "float", "double", "string"
};

static const size_t g_nc_dtype_sizes[] = {
    1, 2, 4, 8,
    1, 2, 4, 8,
    4, 8, 0
};

/* --------- HDF5 implementation --------- */

static int h5io_write_file_stub(h5io_file_t *file, const char *path);

int h5io_open(h5io_file_t *file, const char *path, const char *mode)
{
    return h5io_open_parallel(file, path, mode, NULL);
}

int h5io_open_parallel(h5io_file_t *file, const char *path,
                       const char *mode, void *mpi_comm)
{
    if (!file || !path || !mode) return -1;

    memset(file, 0, sizeof(*file));
    snprintf(file->filename, sizeof(file->filename), "%s", path);
    snprintf(file->mode, sizeof(file->mode), "%s", mode);
    file->use_mpi = (mpi_comm != NULL);
    file->is_open = true;

    file->root = (h5io_group_t *)calloc(1, sizeof(h5io_group_t));
    snprintf(file->root->name, sizeof(file->root->name), "/");
    file->current = file->root;

    if (mode[0] == 'w') {
        FILE *fp = fopen(path, "wb");
        if (fp) {
            fprintf(fp, "# HDF5-like stub file v0.1\n");
            fclose(fp);
        }
    }

    (void)mpi_comm;
    return 0;
}

int h5io_close(h5io_file_t *file)
{
    if (!file || !file->is_open) return -1;

    if (file->root) {
        uint32_t i;
        for (i = 0; i < file->root->dataset_count; i++) {
            h5io_dataset_t *ds = (h5io_dataset_t *)file->root->datasets[i];
            if (ds) free(ds);
        }
        free(file->root);
    }

    file->is_open = false;
    return 0;
}

int h5io_create_group(h5io_file_t *file, const char *name)
{
    h5io_group_t *grp;
    if (!file || !file->is_open || !name) return -1;
    if (file->current->child_group_count >= H5IO_MAX_GROUPS) return -1;

    grp = (h5io_group_t *)calloc(1, sizeof(h5io_group_t));
    snprintf(grp->name, sizeof(grp->name), "%s", name);
    file->current->child_groups[file->current->child_group_count++] =
        (void *)grp;

    return 0;
}

int h5io_open_group(h5io_file_t *file, const char *name)
{
    uint32_t i;
    h5io_group_t *grp;
    if (!file || !file->is_open || !name) return -1;

    for (i = 0; i < file->current->child_group_count; i++) {
        grp = (h5io_group_t *)file->current->child_groups[i];
        if (grp && strcmp(grp->name, name) == 0) {
            file->current = grp;
            return 0;
        }
    }

    if (strcmp(name, "/") == 0) {
        file->current = file->root;
        return 0;
    }

    return -1;
}

int h5io_create_dataset(h5io_file_t *file, h5io_dataset_t *ds)
{
    void *new_ds;
    if (!file || !file->is_open || !ds) return -1;
    if (file->current->dataset_count >= H5IO_MAX_DATASETS) return -1;

    new_ds = calloc(1, sizeof(h5io_dataset_t));
    memcpy(new_ds, ds, sizeof(h5io_dataset_t));
    file->current->datasets[file->current->dataset_count++] = new_ds;

    return 0;
}

int h5io_write_dataset(h5io_file_t *file, const char *name,
                       const void *data)
{
    h5io_dataset_t *ds = NULL;
    uint32_t i;

    if (!file || !file->is_open || !name) return -1;

    for (i = 0; i < file->current->dataset_count; i++) {
        h5io_dataset_t *cur = (h5io_dataset_t *)file->current->datasets[i];
        if (cur && strcmp(cur->name, name) == 0) {
            ds = cur;
            break;
        }
    }

    if (!ds) return -1;

    h5io_write_file_stub(file, name);

    {
        uint64_t total_elems = 1;
        uint8_t d;
        for (d = 0; d < ds->ndims; d++) {
            total_elems *= ds->dims[d];
        }
        ds->data_size = total_elems * h5io_dtype_size(ds->dtype);
    }

    free(ds->data);
    ds->data = malloc(ds->data_size);
    if (data) {
        memcpy(ds->data, data, ds->data_size);
    }

    return 0;
}

int h5io_read_dataset(h5io_file_t *file, const char *name, void *data)
{
    uint32_t i;

    if (!file || !file->is_open || !name || !data) return -1;

    for (i = 0; i < file->current->dataset_count; i++) {
        h5io_dataset_t *ds = (h5io_dataset_t *)file->current->datasets[i];
        if (ds && ds->data && strcmp(ds->name, name) == 0) {
            memcpy(data, ds->data, ds->data_size);
            return 0;
        }
    }

    return -1;
}

int h5io_write_hyperslab(h5io_file_t *file, const char *name,
                         const h5io_hyperslab_t *slab, const void *data)
{
    h5io_dataset_t *ds = NULL;
    uint32_t i;
    uint64_t slab_elems, d;
    size_t elem_size;
    uint64_t plane_size, row_size;
    uint64_t src_plane, src_row;
    uint8_t *dst_base;
    const uint8_t *src_base = (const uint8_t *)data;
    uint64_t slab_dims[H5IO_MAX_DIMS];
    uint64_t src_idx[H5IO_MAX_DIMS];
    uint64_t dst_idx[H5IO_MAX_DIMS];
    uint64_t total;

    if (!file || !file->is_open || !name || !slab || !data) return -1;

    for (i = 0; i < file->current->dataset_count; i++) {
        h5io_dataset_t *cur = (h5io_dataset_t *)file->current->datasets[i];
        if (cur && strcmp(cur->name, name) == 0) {
            ds = cur;
            break;
        }
    }
    if (!ds) return -1;

    if (!ds->data) {
        size_t alloc_size = 1;
        for (d = 0; d < ds->ndims; d++)
            alloc_size *= ds->dims[d];
        alloc_size *= h5io_dtype_size(ds->dtype);
        ds->data = calloc(1, alloc_size);
        ds->data_size = alloc_size;
    }

    elem_size = h5io_dtype_size(ds->dtype);
    dst_base = (uint8_t *)ds->data;

    for (d = 0; d < slab->ndims; d++) {
        slab_dims[d] = slab->block[d] > 0 ? slab->block[d] : 1;
    }

    slab_elems = 1;
    for (d = 0; d < slab->ndims; d++) slab_elems *= slab_dims[d];

    plane_size = h5io_dtype_size(ds->dtype);
    for (d = 0; d < slab->ndims; d++) plane_size *= slab->block[d];

    row_size = h5io_dtype_size(ds->dtype) * slab->block[slab->ndims - 1];

    total = slab_elems;
    for (d = 0; d < slab->ndims; d++) {
        src_idx[d] = 0;
        dst_idx[d] = slab->offset[d];
    }

    for (src_plane = 0; src_plane < total; src_plane++) {
        uint64_t rem = src_plane;
        size_t src_off = 0, dst_off = 0;

        for (d = 0; d < slab->ndims; d++) {
            uint64_t block_dim = slab->block[d] > 0 ? slab->block[d] : 1;
            src_idx[d] = rem % block_dim;
            dst_idx[d] = slab->offset[d] + src_idx[d];
            rem /= block_dim;
        }

        for (d = slab->ndims; d > 0; d--) {
            size_t stride = 1;
            uint8_t p;
            dst_off += dst_idx[d-1];
            src_off += src_idx[d-1];
            for (p = (uint8_t)(d - 1); p > 0; p--) {
                stride *= ds->dims[p];
            }
            dst_off *= elem_size;
            src_off *= elem_size;
        }

        if (src_off < ds->data_size && dst_off < ds->data_size) {
            memcpy(dst_base + dst_off, src_base + src_off, elem_size);
        }
    }

    (void)plane_size;
    (void)row_size;
    (void)src_plane;
    (void)src_row;

    return 0;
}

int h5io_read_hyperslab(h5io_file_t *file, const char *name,
                        const h5io_hyperslab_t *slab, void *data)
{
    h5io_dataset_t *ds = NULL;
    uint32_t i;
    uint64_t d;

    if (!file || !file->is_open || !name || !slab || !data) return -1;

    for (i = 0; i < file->current->dataset_count; i++) {
        h5io_dataset_t *cur = (h5io_dataset_t *)file->current->datasets[i];
        if (cur && strcmp(cur->name, name) == 0) {
            ds = cur;
            break;
        }
    }
    if (!ds || !ds->data) return -1;

    {
        size_t elem_size = h5io_dtype_size(ds->dtype);
        uint8_t *src_base = (uint8_t *)ds->data;
        uint8_t *dst_base = (uint8_t *)data;
        uint64_t slab_elems = 1;
        for (d = 0; d < slab->ndims; d++)
            slab_elems *= (slab->block[d] > 0 ? slab->block[d] : 1);

        for (d = 0; d < slab_elems; d++) {
            uint64_t rem = d;
            size_t src_off = 0, dst_off = 0;
            uint8_t p;
            for (p = 0; p < slab->ndims; p++) {
                uint64_t block_dim = slab->block[p] > 0 ? slab->block[p] : 1;
                uint64_t idx = rem % block_dim;
                src_off += (slab->offset[p] + idx);
                dst_off += idx;
                rem /= block_dim;
            }
            if (src_off < ds->data_size) {
                memcpy(dst_base + d * elem_size, src_base + src_off, elem_size);
            }
        }
    }

    return 0;
}

int h5io_set_collective(h5io_file_t *file, const char *ds_name,
                        bool collective)
{
    uint32_t i;
    if (!file || !file->is_open || !ds_name) return -1;
    for (i = 0; i < file->current->dataset_count; i++) {
        h5io_dataset_t *ds = (h5io_dataset_t *)file->current->datasets[i];
        if (ds && strcmp(ds->name, ds_name) == 0) {
            ds->collective_io = collective;
            return 0;
        }
    }
    return -1;
}

int h5io_set_compression(h5io_dataset_t *ds, h5io_compress_t comp,
                         uint32_t level)
{
    if (!ds) return -1;
    ds->compression = comp;
    ds->compression_level = level;
    return 0;
}

int h5io_set_shuffle(h5io_dataset_t *ds, bool enabled)
{
    if (!ds) return -1;
    ds->shuffle = enabled;
    return 0;
}

int h5io_set_checksum(h5io_dataset_t *ds, bool enabled)
{
    if (!ds) return -1;
    ds->checksum = enabled;
    return 0;
}

int h5io_set_attr(h5io_file_t *file, const char *obj_name,
                  h5io_attr_t *attr)
{
    (void)file;
    (void)obj_name;
    (void)attr;
    return 0;
}

int h5io_get_attr(h5io_file_t *file, const char *obj_name,
                  const char *attr_name, void *data)
{
    (void)file;
    (void)obj_name;
    (void)attr_name;
    (void)data;
    return -1;
}

void h5io_dataset_init(h5io_dataset_t *ds)
{
    if (!ds) return;
    memset(ds, 0, sizeof(*ds));
}

void h5io_hyperslab_init(h5io_hyperslab_t *slab, uint8_t ndims)
{
    if (!slab) return;
    memset(slab, 0, sizeof(*slab));
    slab->ndims = ndims;
}

const char *h5io_dtype_name(h5io_dtype_t dt)
{
    if (dt < 0 || dt > H5IO_DTYPE_COMPOUND) return "unknown";
    return g_dtype_names[dt];
}

size_t h5io_dtype_size(h5io_dtype_t dt)
{
    if (dt < 0 || dt > H5IO_DTYPE_COMPOUND) return 0;
    return g_dtype_sizes[dt];
}

static int h5io_write_file_stub(h5io_file_t *file, const char *path)
{
    (void)file;
    (void)path;
    return 0;
}

/* --------- NetCDF implementation --------- */

int nc_open(nc_file_t *nc, const char *path, const char *mode)
{
    return nc_open_parallel(nc, path, mode, NULL);
}

int nc_open_parallel(nc_file_t *nc, const char *path,
                     const char *mode, void *mpi_comm)
{
    if (!nc || !path || !mode) return -1;
    memset(nc, 0, sizeof(*nc));
    snprintf(nc->filename, sizeof(nc->filename), "%s", path);
    nc->is_open = true;
    nc->parallel = (mpi_comm != NULL);
    (void)mpi_comm;
    return 0;
}

int nc_close(nc_file_t *nc)
{
    if (!nc || !nc->is_open) return -1;
    nc->is_open = false;
    return 0;
}

int nc_def_dim(nc_file_t *nc, const char *name, uint64_t size,
               bool unlimited)
{
    nc_dim_t *dim;
    if (!nc || !nc->is_open || !name) return -1;
    if (nc->dim_count >= NC_MAX_DIMS) return -1;
    dim = &nc->dims[nc->dim_count];
    snprintf(dim->name, sizeof(dim->name), "%s", name);
    dim->size = size;
    dim->unlimited = unlimited;
    nc->dim_count++;
    return 0;
}

int nc_def_var(nc_file_t *nc, nc_var_t *var)
{
    if (!nc || !nc->is_open || !var) return -1;
    if (nc->var_count >= NC_MAX_VARS) return -1;
    memcpy(&nc->vars[nc->var_count], var, sizeof(*var));
    nc->var_count++;
    return 0;
}

int nc_put_var(nc_file_t *nc, const char *name, const void *data)
{
    uint32_t i;
    if (!nc || !nc->is_open || !name || !data) return -1;
    for (i = 0; i < nc->var_count; i++) {
        if (strcmp(nc->vars[i].name, name) == 0) {
            return 0;
        }
    }
    return -1;
}

int nc_get_var(nc_file_t *nc, const char *name, void *data)
{
    (void)nc;
    (void)name;
    (void)data;
    return -1;
}

int nc_put_att(nc_file_t *nc, const char *var_name, h5io_attr_t *attr)
{
    (void)nc;
    (void)var_name;
    (void)attr;
    return 0;
}

int nc_get_att(nc_file_t *nc, const char *var_name,
               const char *attr_name, void *data)
{
    (void)nc;
    (void)var_name;
    (void)attr_name;
    (void)data;
    return -1;
}

int nc_put_global_att(nc_file_t *nc, h5io_attr_t *attr)
{
    if (!nc || !attr) return -1;
    if (nc->global_attr_count >= NC_MAX_ATTRS) return -1;
    nc->global_attrs[nc->global_attr_count] = *attr;
    nc->global_attr_count++;
    return 0;
}

int nc_set_collective(nc_file_t *nc, bool collective)
{
    (void)nc;
    (void)collective;
    return 0;
}

int nc_put_vara(nc_file_t *nc, const char *name,
                const uint64_t *start, const uint64_t *count,
                const void *data)
{
    (void)nc;
    (void)name;
    (void)start;
    (void)count;
    (void)data;
    return 0;
}

int nc_get_vara(nc_file_t *nc, const char *name,
                const uint64_t *start, const uint64_t *count,
                void *data)
{
    (void)nc;
    (void)name;
    (void)start;
    (void)count;
    (void)data;
    return -1;
}

void nc_var_init(nc_var_t *var)
{
    if (!var) return;
    memset(var, 0, sizeof(*var));
}

const char *nc_dtype_name(nc_dtype_t dt)
{
    if (dt < 0 || dt > NC_DTYPE_STRING) return "unknown";
    return g_nc_dtype_names[dt];
}

size_t nc_dtype_size(nc_dtype_t dt)
{
    if (dt < 0 || dt > NC_DTYPE_STRING) return 0;
    return g_nc_dtype_sizes[dt];
}
