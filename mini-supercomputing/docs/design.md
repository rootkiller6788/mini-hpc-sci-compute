# Design Document — mini-supercomputing

## Architecture Overview

```
+------------------------------------------------------------------+
|                     mini-supercomputing                           |
+------------------------------------------------------------------+
|   top500_metrics   |  hpc_cluster  |  slurm_scheduler            |
|  (benchmark sim)   | (node mgmt)   | (job scheduling)            |
+------------------------------------------------------------------+
|  infiniband_fabric  |         hpc_storage_io                     |
|  (RDMA, verbs, SHARP)|      (Lustre, GPFS, MPI-IO, HDF5, NetCDF)|
+---------------------------+--------------------------------------+
```

## Module Design

### 1. top500_metrics — Benchmark Simulation

Simulates the TOP500 benchmark suite including:
- **HPL (Linpack)**: Solves dense linear system Ax=b. Rmax derived from hardware specs multiplied by an efficiency factor (default 0.65) with communication overhead estimation using log2 scaling.
- **Green500**: GFLOPS per watt, incorporating PUE (Power Usage Effectiveness) tiers.
- **HPCG**: Memory-bandwidth-bound metric scaled from HBM bandwidth and GPU memory bandwidth.
- **IO500**: I/O performance with BW score and MD score composited via geometric mean.

Design rationale: Real HPL requires actual computation; simulation uses node spec formulas sufficient for educational modeling and scaling estimates.

### 2. hpc_cluster — Cluster Topology

Models a complete HPC cluster:
- Node roles: login, compute, GPU, management, storage, fat, visualization
- Interconnect: Fat-tree / Dragonfly / Mesh topologies with link speed, latency, bisection BW
- Storage config: FS type, OST count, stripe, burst buffer, flash cache
- Provisioning: xCAT / Warewulf with PXE boot and stateless node config
- Environment modules: Lmod-style load/unload/swap

### 3. slurm_scheduler — Job Scheduling

Implements core Slurm scheduling concepts:
- Partitions with node/core/memory/time limits
- Backfill: small jobs fill gaps ahead of large pending jobs (uses backfill_depth window)
- Fairshare: priority boost based on waiting time (priority decay model)
- Job arrays: generate N similar jobs with $SLURM_ARRAY_TASK_ID
- Dependencies: job chains (after, afterok)
- GRES: generic resource scheduling (GPU, FPGA, NVSwitch)
- Preemption: low-priority job eviction for high-priority work

### 4. infiniband_fabric — Network Simulation

Virtualized InfiniBand fabric with:
- Device model: HCA devices with GUID, LID, port state
- QP lifecycle: RESET -> INIT -> RTR -> RTS (standard IB state machine)
- RDMA operations: one-sided read/write, two-sided send/recv
- Memory registration: ibv_reg_mr with LKEY/RKEY
- Completion queue: ibv_poll_cq for work completion
- SHARP: in-network reduction tree for MPI Allreduce acceleration
- Bandwidth model: per-signaling-rate effective BW with encoding overhead

### 5. hpc_storage_io — I/O Subsystem

Multi-tier storage stack:
- Lustre: MDS/MDT for metadata, OSS/OST for data, configurable stripe count/size
- GPFS: NSD blocks, replication, AFM, compression
- Burst buffer: NVMe staging layer for checkpoint burst I/O
- MPI-IO: independent, collective, two-phase with aggregators
- HDF5: dataset creation, hyperslab read/write
- NetCDF: climate/weather data with dimensions, variables, attributes

## Data Flow

```
Application -> Slurm submit -> Scheduler -> Allocate nodes
    -> MPI_Init -> HPL/HPCG benchmark
    -> MPI-IO -> Lustre OSTs (striped) or GPFS NSDs
    -> HDF5/NetCDF library -> POSIX I/O -> Parallel FS
    -> Burst buffer (stage-in/out for checkpoint)
    -> Slurm complete -> Job accounting
```

## Design Principles

1. **Educational accuracy**: Formulas reflect real HPC scaling behavior (log2 for latency, sqrt for bandwidth)
2. **Composability**: Structures can be freely mixed (cluster + scheduler + storage)
3. **C99 compatibility**: No POSIX extensions needed, standard C library only
4. **Header-only config**: All structs visible for easy inspection
5. **Verbose output**: printf-based tracing for teaching/learning

## Line Count Summary

| Component          | Files | Lines (min) |
|-------------------|-------|-------------|
| Headers           | 5     | ~80-120     |
| Sources           | 5     | ~130-180    |
| Examples          | 3     | ~250+       |
| Demos             | 2     | ~250+       |
| Docs              | 2     | ~100+       |
| README + Makefile | 2     | ~30+        |
