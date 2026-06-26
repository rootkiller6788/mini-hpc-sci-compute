#include "hpc_io_hdf5.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

#define NX 64
#define NY 64
#define NZ 32

static void generate_temperature_field(double *T, uint32_t nx, uint32_t ny,
                                       uint32_t nz)
{
    uint32_t i, j, k;
    for (k = 0; k < nz; k++) {
        for (j = 0; j < ny; j++) {
            for (i = 0; i < nx; i++) {
                double x = (double)i / (double)nx;
                double y = (double)j / (double)ny;
                double z = (double)k / (double)nz;
                double idx = (k * ny + j) * nx + i;
                T[(size_t)idx] = 300.0 +
                    50.0 * sin(2.0 * M_PI * x) * cos(2.0 * M_PI * y) +
                    25.0 * z;
            }
        }
    }
}

int main(void)
{
    h5io_file_t h5;
    nc_file_t nc;
    h5io_dataset_t ds_temp, ds_pressure;
    h5io_hyperslab_t slab;
    double *data, *subdata;
    uint32_t i, j;

    printf("=== HDF5 / NetCDF I/O Example ===\n\n");

    /* ======== HDF5 ======== */
    printf("--- HDF5: create file and datasets ---\n");

    h5io_open(&h5, "example.h5", "w");

    h5io_create_group(&h5, "climate_data");
    h5io_open_group(&h5, "climate_data");

    /* 3D temperature dataset with chunked storage and compression */
    h5io_dataset_init(&ds_temp);
    snprintf(ds_temp.name, sizeof(ds_temp.name), "temperature");
    ds_temp.dtype = H5IO_DTYPE_FLOAT64;
    ds_temp.ndims = 3;
    ds_temp.dims[0] = NX;
    ds_temp.dims[1] = NY;
    ds_temp.dims[2] = NZ;
    ds_temp.maxdims[0] = NX;
    ds_temp.maxdims[1] = NY;
    ds_temp.maxdims[2] = NZ;
    ds_temp.chunked = true;
    ds_temp.chunk_dims[0] = 16;
    ds_temp.chunk_dims[1] = 16;
    ds_temp.chunk_dims[2] = 8;
    h5io_set_compression(&ds_temp, H5IO_COMPRESS_ZLIB, 6);
    h5io_set_shuffle(&ds_temp, true);
    h5io_set_checksum(&ds_temp, true);
    ds_temp.collective_io = true;
    ds_temp.fill_value = -999.0;
    ds_temp.fill_value_set = true;
    h5io_create_dataset(&h5, &ds_temp);

    /* 2D surface pressure */
    h5io_dataset_init(&ds_pressure);
    snprintf(ds_pressure.name, sizeof(ds_pressure.name), "surface_pressure");
    ds_pressure.dtype = H5IO_DTYPE_FLOAT64;
    ds_pressure.ndims = 2;
    ds_pressure.dims[0] = NX;
    ds_pressure.dims[1] = NY;
    ds_pressure.chunked = true;
    ds_pressure.chunk_dims[0] = 32;
    ds_pressure.chunk_dims[1] = 32;
    h5io_set_compression(&ds_pressure, H5IO_COMPRESS_SZIP, 8);
    h5io_create_dataset(&h5, &ds_pressure);

    data = (double *)calloc((size_t)NX * NY * NZ, sizeof(double));
    generate_temperature_field(data, NX, NY, NZ);
    printf("Generated 3D temperature field: %u x %u x %u = %lu elements\n",
           NX, NY, NZ, (unsigned long)(NX * NY * NZ));

    h5io_write_dataset(&h5, "temperature", data);
    printf("Wrote temperature dataset.\n");

    {
        double *psurf = (double *)calloc(NX * NY, sizeof(double));
        for (j = 0; j < NY; j++)
            for (i = 0; i < NX; i++)
                psurf[j * NX + i] = data[0 * NY * NX + j * NX + i];
        h5io_write_dataset(&h5, "surface_pressure", psurf);
        printf("Wrote surface pressure dataset.\n");
        free(psurf);
    }

    /* Hyperslab: partial I/O test */
    {
        double *readback = (double *)calloc(NX * NY * NZ, sizeof(double));

        h5io_hyperslab_init(&slab, 3);
        slab.offset[0] = 8; slab.count[0] = 1; slab.block[0] = 16;
        slab.offset[1] = 8; slab.count[1] = 1; slab.block[1] = 16;
        slab.offset[2] = 4; slab.count[2] = 1; slab.block[2] = 8;

        subdata = (double *)calloc(16 * 16 * 8, sizeof(double));

        h5io_read_hyperslab(&h5, "temperature", &slab, subdata);
        printf("Read hyperslab: 16x16x8 subregion (%.1f min, %.1f max)\n",
               subdata[0], subdata[16*16*8 - 1]);

        free(subdata);
        free(readback);
    }

    h5io_close(&h5);
    printf("Closed HDF5 file.\n\n");

    /* ======== NetCDF ======== */
    printf("--- NetCDF: create CF-compliant file ---\n");

    nc_open(&nc, "example.nc", "w");

    nc_def_dim(&nc, "time", 0, true);
    nc_def_dim(&nc, "lon", 360, false);
    nc_def_dim(&nc, "lat", 180, false);
    nc_def_dim(&nc, "level", 37, false);

    {
        nc_var_t var_temp, var_u, var_v;
        h5io_attr_t att_units, att_long_name, att_missing;

        nc_var_init(&var_temp);
        snprintf(var_temp.name, sizeof(var_temp.name), "ta");
        var_temp.dtype = NC_DTYPE_FLOAT32;
        var_temp.ndims = 4;
        snprintf(var_temp.dim_names[0], NC_MAX_NAME, "time");
        snprintf(var_temp.dim_names[1], NC_MAX_NAME, "level");
        snprintf(var_temp.dim_names[2], NC_MAX_NAME, "lat");
        snprintf(var_temp.dim_names[3], NC_MAX_NAME, "lon");
        var_temp.deflate_level = 4;
        var_temp.shuffle = true;
        var_temp.chunked = true;
        var_temp.chunk_shape[0] = 1;
        var_temp.chunk_shape[1] = 9;
        var_temp.chunk_shape[2] = 45;
        var_temp.chunk_shape[3] = 90;
        nc_def_var(&nc, &var_temp);

        nc_var_init(&var_u);
        snprintf(var_u.name, sizeof(var_u.name), "ua");
        var_u.dtype = NC_DTYPE_FLOAT32;
        var_u.ndims = 4;
        snprintf(var_u.dim_names[0], NC_MAX_NAME, "time");
        snprintf(var_u.dim_names[1], NC_MAX_NAME, "level");
        snprintf(var_u.dim_names[2], NC_MAX_NAME, "lat");
        snprintf(var_u.dim_names[3], NC_MAX_NAME, "lon");
        nc_def_var(&nc, &var_u);

        nc_var_init(&var_v);
        snprintf(var_v.name, sizeof(var_v.name), "va");
        var_v.dtype = NC_DTYPE_FLOAT32;
        var_v.ndims = 4;
        snprintf(var_v.dim_names[0], NC_MAX_NAME, "time");
        snprintf(var_v.dim_names[1], NC_MAX_NAME, "level");
        snprintf(var_v.dim_names[2], NC_MAX_NAME, "lat");
        snprintf(var_v.dim_names[3], NC_MAX_NAME, "lon");
        nc_def_var(&nc, &var_v);

        memset(&att_units, 0, sizeof(att_units));
        snprintf(att_units.name, sizeof(att_units.name), "units");
        att_units.dtype = H5IO_DTYPE_STRING;
        att_units.size = strlen("K");
        att_units.data = (void *)"K";
        nc_put_att(&nc, "ta", &att_units);

        memset(&att_long_name, 0, sizeof(att_long_name));
        snprintf(att_long_name.name, sizeof(att_long_name.name), "long_name");
        att_long_name.dtype = H5IO_DTYPE_STRING;
        att_long_name.size = strlen("Air Temperature");
        att_long_name.data = (void *)"Air Temperature";
        nc_put_att(&nc, "ta", &att_long_name);

        memset(&att_missing, 0, sizeof(att_missing));
        snprintf(att_missing.name, sizeof(att_missing.name), "missing_value");
        att_missing.dtype = H5IO_DTYPE_FLOAT32;
        att_missing.size = sizeof(float);
        {
            float fv = 1.0e20f;
            att_missing.data = &fv;
        }
        nc_put_att(&nc, "ta", &att_missing);

        {
            h5io_attr_t glob_attr;
            memset(&glob_attr, 0, sizeof(glob_attr));
            snprintf(glob_attr.name, sizeof(glob_attr.name), "Conventions");
            glob_attr.dtype = H5IO_DTYPE_STRING;
            glob_attr.size = strlen("CF-1.8");
            glob_attr.data = (void *)"CF-1.8";
            nc_put_global_att(&nc, &glob_attr);
        }
        {
            h5io_attr_t glob_attr;
            memset(&glob_attr, 0, sizeof(glob_attr));
            snprintf(glob_attr.name, sizeof(glob_attr.name), "source");
            glob_attr.dtype = H5IO_DTYPE_STRING;
            glob_attr.size = strlen("mini-scientific-workflow");
            glob_attr.data = (void *)"mini-scientific-workflow";
            nc_put_global_att(&nc, &glob_attr);
        }
    }

    printf("NetCDF dimensions:\n");
    printf("  time (unlimited), lon=%u, lat=%u, level=%u\n",
           360u, 180u, 37u);
    printf("Variables: ta(time,level,lat,lon), ua, va\n");
    printf("CF conventions: CF-1.8\n");

    nc_close(&nc);
    printf("Closed NetCDF file.\n\n");

    free(data);

    {
        double *dptr = (double *)calloc(10, sizeof(double));
        h5io_file_t hmem;
        h5io_dataset_t ds;
        h5io_open(&hmem, ":memory:", "w");
        h5io_dataset_init(&ds);
        snprintf(ds.name, sizeof(ds.name), "scalars");
        ds.dtype = H5IO_DTYPE_FLOAT64;
        ds.ndims = 1;
        ds.dims[0] = 10;
        h5io_create_dataset(&hmem, &ds);
        for (i = 0; i < 10; i++) dptr[i] = (double)i * 1.5;
        h5io_write_dataset(&hmem, "scalars", dptr);
        printf("In-memory dataset: wrote 10 elements to :memory:\n");
        h5io_close(&hmem);
        free(dptr);
    }

    printf("Done.\n");
    return 0;
}
