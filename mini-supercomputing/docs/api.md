# API Reference — mini-supercomputing

## top500_metrics.h

### Functions

```c
double compute_theoretical_peak(const compute_node_spec_t *node, uint64_t node_count);
```
Calculate Rpeak (theoretical TFLOPS) from CPU sockets/cores/ghz/flops and GPU specs.

```c
double simulate_hpl_rmax(const compute_node_spec_t *node, uint64_t node_count, double scale_factor);
```
Estimate Rmax (achieved TFLOPS) using efficiency factor and communication overhead.

```c
double compute_efficiency(double rmax, double rpeak);
```
Return Rmax / Rpeak ratio.

```c
void compute_green500(const top500_entry_t *entry, green500_metrics_t *green);
```
Compute Green500 metrics (GFLOPS/W, PUE, cooling overhead).

```c
double simulate_hpcg_performance(const compute_node_spec_t *node, uint64_t node_count);
```
Estimate HPCG TFLOPS from memory bandwidth and scaling efficiency.

```c
void simulate_io500(io500_metrics_t *io500, uint64_t num_nodes, double storage_bw_gbs);
```
Simulate IO500 scores (IOR easy/hard, MDtest easy/hard, find).

```c
void run_full_hpl_simulation(const compute_node_spec_t *node, uint64_t node_count,
                              const hpl_params_t *params, hpl_result_t *result);
```
Full HPL simulation including matrix size, elapsed time, residual norm.

```c
void print_top500_report(const top500_entry_t *entry);
void print_hpl_diagnostics(const hpl_result_t *result);
void init_default_hpl_params(hpl_params_t *params, uint64_t matrix_size);
```

### Key Types

| Type | Description |
|------|-------------|
| `compute_node_spec_t` | CPU/GPU core counts, frequencies, memory BW |
| `top500_entry_t` | Full TOP500 submission fields |
| `green500_metrics_t` | Power efficiency metrics |
| `hpcg_metrics_t` | Sparse solver performance |
| `io500_metrics_t` | I/O benchmark composite scores |
| `hpl_result_t` | HPL run diagnostics |
| `benchmark_type_t` | HPL / HPCG / IO500 / Green500 / MIXED |
| `node_arch_t` | CPU_ONLY / CPU_GPU / FPGA / ARM / RISC-V / Vector / ManyCore |

---

## hpc_cluster.h

### Functions

```c
void cluster_init(hpc_cluster_t *cluster, const char *name);
void cluster_add_node(hpc_cluster_t *cluster, const char *hostname, node_role_t role,
                      uint64_t cores, uint64_t memory_gb, double cpu_ghz);
void cluster_add_gpu_node(hpc_cluster_t *cluster, const char *hostname,
                          uint64_t cores, uint64_t memory_gb, double cpu_ghz,
                          uint64_t gpus, const char *gpu_model);
void cluster_configure_interconnect(hpc_cluster_t *cluster, interconnect_type_t type,
                                    topology_type_t topo, double link_speed_gbps);
void cluster_configure_storage(hpc_cluster_t *cluster, storage_fs_type_t fs,
                                uint64_t capacity_tb, double bw_gbs);
void cluster_configure_provisioning(hpc_cluster_t *cluster, provisioner_type_t prov,
                                     const char *os_image);
bool cluster_provision(hpc_cluster_t *cluster);
```

### Module Management

```c
void module_load(hpc_cluster_t *cluster, const char *name, const char *version);
void module_unload(hpc_cluster_t *cluster, const char *name);
bool module_is_loaded(const hpc_cluster_t *cluster, const char *name);
void module_list(const hpc_cluster_t *cluster);
void module_swap(hpc_cluster_t *cluster, const char *old_name,
                 const char *new_name, const char *new_version);
```

### Query Functions

```c
void cluster_print_topology(const hpc_cluster_t *cluster);
void cluster_print_summary(const hpc_cluster_t *cluster);
double cluster_compute_peak_tflops(const hpc_cluster_t *cluster);
uint64_t cluster_available_cores(const hpc_cluster_t *cluster);
void cluster_health_check(const hpc_cluster_t *cluster);
```

### Key Types

| Type | Description |
|------|-------------|
| `hpc_node_t` | Single node (hostname, cores, mem, GPUs, role) |
| `hpc_cluster_t` | Full cluster topology (max 8192 nodes) |
| `interconnect_config_t` | Fabric topology, link speeds, RDMA/SHARP flags |
| `storage_config_t` | FS type, OST/NSD counts, stripe config |
| `provisioning_config_t` | Boot protocol, OS image, timeout |
| `environment_module_t` | Lmod module entry |
| `node_role_t` | LOGIN / COMPUTE / GPU / MGMT / STORAGE / FAT / VIZ |
| `interconnect_type_t` | Eth 1G..100G / IB FDR..XDR / OmniPath / Slingshot |
| `topology_type_t` | FatTree / Dragonfly / Mesh / Torus / Hypercube |
| `storage_fs_type_t` | NFS / Lustre / GPFS / BeeGFS / WekaFS / DAOS |
| `provisioner_type_t` | xCAT / Warewulf / Bright / Ansible / Puppet |

---

## slurm_scheduler.h

### Functions

```c
void slurm_init(slurm_controller_t *ctrl);
void slurm_add_partition(slurm_controller_t *ctrl, const char *name,
                          uint64_t nodes, uint64_t cores, uint64_t memory_gb,
                          uint64_t max_time_m, scheduling_policy_t policy);

slurm_job_t* slurm_job_create(slurm_controller_t *ctrl, const char *name,
                               const char *partition, uint64_t nodes,
                               uint64_t tasks, uint64_t cpus_per_task,
                               uint64_t memory_mb, uint64_t time_limit_m);
uint32_t slurm_job_submit(slurm_controller_t *ctrl, slurm_job_t *job);
bool slurm_job_cancel(slurm_controller_t *ctrl, uint32_t job_id);
bool slurm_job_hold(slurm_controller_t *ctrl, uint32_t job_id);
bool slurm_job_release(slurm_controller_t *ctrl, uint32_t job_id);
```

### Scheduling

```c
void slurm_schedule(slurm_controller_t *ctrl);
uint64_t slurm_schedule_backfill(slurm_controller_t *ctrl, uint64_t available_nodes);
void slurm_schedule_fairshare(slurm_controller_t *ctrl);
void slurm_preempt_jobs(slurm_controller_t *ctrl, uint64_t nodes_needed);
void slurm_simulate(slurm_controller_t *ctrl, uint64_t cycles);
```

### Job Arrays & Dependencies

```c
void slurm_generate_job_array(slurm_controller_t *ctrl, slurm_job_array_t *array_def);
void slurm_set_job_dependency(slurm_job_t *job, uint32_t dep_job_id);
```

### GRES

```c
void slurm_add_gres(slurm_job_t *job, const char *name, uint64_t count,
                    hetero_component_t type);
```

### Display & Accounting

```c
void slurm_print_queue(const slurm_controller_t *ctrl);
void slurm_print_job(const slurm_job_t *job);
const char* slurm_job_state_string(slurm_job_state_t state);
void slurm_sacct(const slurm_controller_t *ctrl, uint32_t job_id);
double slurm_fairshare_score(const slurm_controller_t *ctrl, const char *account);
```

### Key Types

| Type | Description |
|------|-------------|
| `slurm_job_t` | Job descriptor (ID, nodes, tasks, mem, time, state, deps, GRES) |
| `slurm_partition_t` | Queue/partition definition |
| `slurm_controller_t` | Global scheduler state (queues, next_id, policies) |
| `slurm_job_array_t` | Array job definition (range, step, max simultaneous) |
| `gres_request_t` | Generic resource request (GPU, FPGA, NVSwitch) |
| `slurm_job_state_t` | PENDING / RUNNING / COMPLETING / COMPLETED / FAILED / ... |
| `scheduling_policy_t` | FIFO / Backfill / Fairshare / Gang / Preemption |
| `hetero_component_t` | CUDA / ROCm / FPGA / NVSwitch |

---

## infiniband_fabric.h

### Functions

```c
void ib_fabric_init(ib_fabric_t *fabric);
bool ib_device_open(ib_fabric_t *fabric, uint32_t idx);
bool ib_port_up(ibv_device_t *dev, uint8_t port);

bool ib_create_qp(ib_fabric_t *fabric, uint32_t dev_idx, ib_qp_type_t type,
                  uint32_t send_wr, uint32_t recv_wr, uint32_t *qp_idx);
bool ib_modify_qp_to_init(ibv_qp_t *qp, uint32_t port);
bool ib_modify_qp_to_rtr(ibv_qp_t *qp, uint32_t dest_qp, uint16_t dest_lid,
                          uint32_t path_mtu, uint32_t rq_psn);
bool ib_modify_qp_to_rts(ibv_qp_t *qp, uint32_t sq_psn);
bool ib_connect_rc(ib_fabric_t *fabric, uint32_t qp_idx, uint32_t dest_qp_idx);

bool ib_create_cq(ib_fabric_t *fabric, uint32_t cqe, uint32_t *cq_idx);
bool ib_reg_mr(ib_fabric_t *fabric, void *buf, uint64_t length,
               uint32_t access, uint32_t *mr_idx);
bool ib_post_send(ib_fabric_t *fabric, uint32_t qp_idx, ibv_send_wr_t *wr);
bool ib_post_recv(ib_fabric_t *fabric, uint32_t qp_idx, ibv_recv_wr_t *wr);
bool ib_poll_cq(ib_fabric_t *fabric, uint32_t cq_idx, ibv_wc_t *wc);

void ib_subnet_scan(ib_fabric_t *fabric);
bool ib_sharp_create_tree(ib_fabric_t *fabric, sharp_reduce_op_t op,
                           uint32_t agg_count, uint64_t *tree_id);
bool ib_sharp_reduce(ib_fabric_t *fabric, uint64_t tree_id,
                      const void *input, void *output, uint64_t count);

void ib_print_device_info(const ibv_device_t *dev);
void ib_print_qp_info(const ibv_qp_t *qp);
void ib_print_fabric_summary(const ib_fabric_t *fabric);
double ib_bandwidth_gbps(ib_speed_t speed, uint32_t width);
void ib_simulate_rdma_transfer(const ib_fabric_t *fabric, uint64_t bytes,
                                double *latency_us, double *bw_gbps);
```

### Key Types

| Type | Description |
|------|-------------|
| `ib_fabric_t` | Virtual IB fabric (devices, QPs, CQs, MRs, SHARP trees) |
| `ibv_device_t` | HCA device (GUID, LID, speed, ports) |
| `ibv_qp_t` | Queue pair (send/recv queues, state, MTU, PSN) |
| `ibv_cq_t` | Completion queue (WC ring buffer) |
| `ibv_mr_t` | Memory region (addr, length, LKEY, RKEY) |
| `ibv_send_wr_t` | Send work request (SGE list, opcode, RDMA/ATOMIC data) |
| `ibv_recv_wr_t` | Receive work request |
| `ibv_wc_t` | Work completion (WR ID, byte_len, status) |
| `ibv_sge_t` | Scatter/gather element |
| `sharp_tree_t` | SHARP reduction tree descriptor |
| `ib_speed_t` | SDR(2.5) .. GDR(400) signal rates |
| `ib_qp_type_t` | RC / UC / UD / RAW / XRC |
| `ib_qp_state_t` | RESET / INIT / RTR / RTS / SQD / SQE / ERR |
| `ibv_wr_opcode_t` | SEND / RDMA_WRITE / RDMA_READ / ATOMIC / SHARP_REDUCE |
| `sharp_reduce_op_t` | SUM / MIN / MAX / PROD / LOR / LAND / BOR / BAND |

---

## hpc_storage_io.h

### Lustre Functions

```c
void lustre_init(lustre_fs_t *fs, const char *name, const char *mount);
void lustre_add_ost(lustre_fs_t *fs, uint64_t capacity_tb, double bw_mbs, const char *server);
void lustre_add_mdt(lustre_fs_t *fs, uint64_t capacity_tb, double bw_mbs, const char *server);
bool lustre_mount(lustre_fs_t *fs);
bool lustre_unmount(lustre_fs_t *fs);
void lustre_set_stripe(lustre_fs_t *fs, const char *path, uint64_t stripe_size, uint32_t stripe_count);
void lustre_get_stripe(lustre_fs_t *fs, const char *path, lustre_stripe_info_t *info);
double lustre_write_benchmark(const lustre_fs_t *fs, uint64_t file_size, uint32_t stripe_count, uint32_t num_clients);
double lustre_read_benchmark(const lustre_fs_t *fs, uint64_t file_size, uint32_t stripe_count, uint32_t num_clients);
void lustre_print_info(const lustre_fs_t *fs);
double lustre_optimal_stripe_size(uint64_t file_size, uint32_t ost_count);
```

### GPFS Functions

```c
void gpfs_init(gpfs_fs_t *fs, const char *name, const char *mount);
void gpfs_add_nsd(gpfs_fs_t *fs, uint64_t capacity_tb, const char *server, bool is_metadata);
bool gpfs_mount(gpfs_fs_t *fs);
void gpfs_print_info(const gpfs_fs_t *fs);
```

### Burst Buffer Functions

```c
void burst_buffer_init(burst_buffer_t *bb, uint64_t capacity_tb, uint64_t num_nvme);
double burst_buffer_stage_in(burst_buffer_t *bb, uint64_t data_size_gb);
double burst_buffer_stage_out(burst_buffer_t *bb, uint64_t data_size_gb);
void burst_buffer_print_info(const burst_buffer_t *bb);
```

### MPI-IO Functions

```c
double mpi_io_benchmark_write(const mpi_io_config_t *config);
double mpi_io_benchmark_read(const mpi_io_config_t *config);
double mpi_io_two_phase_time(const mpi_io_config_t *config);
void mpi_io_configure(mpi_io_config_t *config, mpi_io_mode_t mode, uint32_t num_procs, uint64_t file_size_mb);
void mpi_io_print_summary(const mpi_io_config_t *config);
```

### HDF5 Functions

```c
void hdf5_file_init(hdf5_file_t *file, const char *filename);
void hdf5_create_dataset(hdf5_file_t *file, const char *name, uint32_t ndims, const uint64_t *dims, uint32_t type_size);
void hdf5_write_hyperslab(hdf5_file_t *file, const char *ds_name, const hdf5_hyperslab_t *slab, const void *data);
void hdf5_read_hyperslab(hdf5_file_t *file, const char *ds_name, const hdf5_hyperslab_t *slab, void *buffer);
void hdf5_file_close(hdf5_file_t *file);
void hdf5_print_info(const hdf5_file_t *file);
void hdf5_build_hyperslab(hdf5_hyperslab_t *slab, uint32_t ndims, const uint64_t *start,
                          const uint64_t *count, const uint64_t *stride, const uint64_t *block);
```

### NetCDF Functions

```c
void netcdf_file_init(netcdf_file_t *file, const char *filename, bool netcdf4);
void netcdf_define_dim(netcdf_file_t *file, const char *name, uint64_t size);
void netcdf_define_var(netcdf_file_t *file, const char *name, netcdf_type_t type,
                        uint32_t ndims, const char **dim_names);
void netcdf_write_var(netcdf_file_t *file, const char *name, const void *data);
void netcdf_read_var(const netcdf_file_t *file, const char *name, void *buffer);
void netcdf_file_close(netcdf_file_t *file);
void netcdf_print_info(const netcdf_file_t *file);
```

### Comparison

```c
void storage_io_compare(const lustre_fs_t *lustre, const gpfs_fs_t *gpfs,
                         const burst_buffer_t *bb, uint64_t file_size_gb);
```

### Key Types

| Type | Description |
|------|-------------|
| `lustre_fs_t` | Lustre FS (OSTs, MDTs, stripe config) |
| `lustre_ost_t` | Object Storage Target |
| `lustre_mdt_t` | Metadata Target |
| `lustre_stripe_info_t` | Per-file stripe mapping |
| `gpfs_fs_t` | GPFS/Spectrum Scale (NSDs, replication) |
| `gpfs_nsd_t` | Network Shared Disk |
| `burst_buffer_t` | NVMe-based burst buffer |
| `mpi_io_config_t` | MPI-IO configuration |
| `hdf5_file_t` / `hdf5_dataset_t` / `hdf5_hyperslab_t` | HDF5 model |
| `netcdf_file_t` / `netcdf_variable_t` | NetCDF model |
| `mpi_io_mode_t` | Independent / Collective / TwoPhase / Noncontiguous / SharedFile / Sieve |
| `lustre_stripe_policy_t` | Count / Size / Both / Auto |
| `netcdf_type_t` | Byte .. String (12 types) |
