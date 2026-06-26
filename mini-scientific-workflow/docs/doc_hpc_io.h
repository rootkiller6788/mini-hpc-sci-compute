#ifndef DOC_HPC_IO_H
#define DOC_HPC_IO_H

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
   mini-scientific-workflow — Documentation: HPC I/O Module
   ========================================================================

   Overview
   --------
   The HPC I/O module provides a unified API for HDF5 and NetCDF file I/O,
   supporting hierarchical data, chunked storage, hyperslab selection,
   parallel collective I/O, compression, and CF conventions.

   HDF5 — Hierarchical Data Format
   --------------------------------

   Data Model:  file → group → dataset
     - File:    top-level container
     - Group:   namespacing (analogous to directories)
     - Dataset: typed, multi-dimensional array

   Dataset Properties:
     - shape  — multi-dimensional with up to H5IO_MAX_DIMS dimensions
     - datatype — INT8 through FLOAT64, STRING, COMPOUND
     - chunked storage — split dataset into tiles for efficient I/O
     - compression — zlib/deflate, szip, lzf, or blosc
     - shuffle — byte-shuffle filter to improve compression ratio
     - checksum — Fletcher32 checksum for data integrity

   Hyperslab Selection:
     - offset + count + stride + block
     - Enables reading/writing subregions of a dataset
     - Critical for multi-file and out-of-core processing

   Collective I/O:
     - Enable with `h5io_set_collective()` for MPI processes
     - Underlying MPI-IO aggregates small requests into large ones

   NetCDF — Network Common Data Form
   ---------------------------------

   CF Conventions:
     - Dimensions: define array axes (time, lat, lon, level)
     - Variables: N-dimensional arrays attached to dimensions
     - Attributes: metadata attached to variables
     - Global attributes on the file itself

   Dataset creation example:
   ```
   nc_def_dim(&nc, "lon", 360, false);
   nc_def_dim(&nc, "lat", 180, false);

   nc_var_t var;
   nc_var_init(&var);
   snprintf(var.name, sizeof(var.name), "ta");
   var.dtype = NC_DTYPE_FLOAT32;
   var.ndims = 2;
   snprintf(var.dim_names[0], NC_MAX_NAME, "lat");
   snprintf(var.dim_names[1], NC_MAX_NAME, "lon");
   nc_def_var(&nc, &var);
   ```

   Parallel pNetCDF:
     - `nc_open_parallel()` with MPI communicator
     - `nc_set_collective()` enables collective reads/writes
     - `nc_put_vara()` / `nc_get_vara()` for sub-array access

   Performance Considerations
   --------------------------
   - Use chunk sizes of 1-10 MB for good I/O throughput
   - Align chunks to I/O boundaries (e.g., multiples of 4KB)
   - Enable collective I/O when multiple MPI ranks read/write the same dataset
   - zlib compression level 4-6 offers good speed/ratio tradeoff
   - Use shuffle filter before compression for floating-point data
   - Hyperslab selections should be contiguous for best performance

   Best Practices
   --------------
   1. Group related datasets into HDF5 groups
   2. Always set fill values for sparse datasets
   3. Use unlimited dimensions for growing datasets
   4. Add CF-compliant attributes: units, long_name, missing_value
   5. Prefer `h5io_dataset_init()` / `nc_var_init()` before configuration

   See Also
   --------
   - dag_workflow.h         — Integrate I/O into workflow tasks
   - checkpoint_strategy.h  — HDF5-based checkpoint files
   - provenance_repro.h     — Track I/O artifacts in provenance
*/

#ifdef __cplusplus
}
#endif

#endif /* DOC_HPC_IO_H */
