# mini-supercomputing — 超级计算 (C 语言实现)

## Overview

A comprehensive C99 library for HPC/supercomputing concepts, covering:

- **TOP500 Metrics** — Linpack (HPL) benchmark, Rmax/Rpeak, Green500, HPCG, IO500
- **HPC Cluster Architecture** — login/compute/management nodes, interconnects, storage, provisioning
- **Slurm Scheduler** — job submission (#SBATCH), backfill, fairshare, gang scheduling, job arrays
- **InfiniBand Fabric** — HDR/NDR, RDMA, QP/verbs API, RC/UD, SHARP reduction
- **HPC Storage & I/O** — Lustre striping, GPFS, burst buffer, MPI-IO, HDF5, NetCDF

## Structure

```
mini-supercomputing/
├── include/          # 5 header files
├── src/              # 5 source implementations (130+ lines each)
├── examples/         # 3 example programs (250+ lines each)
├── demo/             # 2 demo programs (250+ lines each)
├── docs/             # design.md + api.md
├── Makefile
└── README.md
```

## Building

```bash
make          # build static library + all examples/demos
make clean    # remove build artifacts
make run-examples  # build and run examples
make run-demos     # build and run demos
```

## Requirements

- GCC or Clang with C99 support
- `-lm` (math library)

## License

MIT
