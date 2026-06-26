# mini-scientific-workflow — 科学工作流 (C 语言实现)

A lightweight C99 library for scientific workflow management on HPC clusters:
DAG-based task scheduling, containerized execution (Singularity/Apptainer),
HDF5/NetCDF parallel I/O, checkpoint/restart strategies, and provenance tracking.

## Modules

| Module | Header | Description |
|--------|--------|-------------|
| DAG Workflow | `dag_workflow.h` | Task graph, lazy eval, topological scheduler, retry, checkpoint |
| Container | `container_singularity.h` | Singularity/Apptainer: SIF, bind mounts, MPI, GPU, .def recipes |
| HPC I/O | `hpc_io_hdf5.h` | HDF5 hierarchical, NetCDF CF, chunked, hyperslab, collective I/O |
| Checkpoint | `checkpoint_strategy.h` | Periodic save, MTBF-aware, multi-level SSD/PFS, SCR, DMTCP |
| Provenance | `provenance_repro.h` | Input/output recording, reproducibility, MLflow, Jupyter |

## Build

```
make all          # Build library + examples + demos
make lib          # Build libsciflows.a only
make examples     # Build example programs
make demos        # Build demonstration programs
make clean        # Remove build artifacts
```

## Requirements

- C99 compiler (GCC, Clang, Intel C)
- POSIX threads (pthreads)
- Optional: HDF5, NetCDF-C, MPI
