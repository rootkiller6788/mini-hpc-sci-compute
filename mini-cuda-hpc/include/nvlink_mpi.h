#ifndef NVLINK_MPI_H
#define NVLINK_MPI_H

#ifdef __cplusplus
extern "C" {
#endif

#include <cuda_runtime.h>
#include <stddef.h>

/* ========================================================================
 * NVLink & GPU-Aware MPI — 多 GPU 互联
 * ========================================================================
 *
 * NVLink:
 *   High-bandwidth GPU-to-GPU interconnect (A100: 600 GB/s, H100: 900 GB/s).
 *   Topology: mesh (DGX-1), cube-mesh (DGX-2), fully connected (DGX A100).
 *   Query via nvidia-smi topo -m.
 *
 * GPU-Aware MPI:
 *   MPI library can directly read/write GPU buffers.
 *   No staging buffer needed on CPU.
 *   MPICH, OpenMPI, MVAPICH2 all support CUDA-aware MPI.
 *
 * GPUDirect:
 *   P2P (Peer-to-Peer): Direct GPU↔GPU memory access across PCIe/NVLink.
 *   RDMA:  GPU memory → NIC DMA → remote node (bypasses CPU).
 *         Requires InfiniBand/RoCE + GPUdirect RDMA driver + nvidia-peermem.
 *
 * CUDA IPC (Inter-Process Communication):
 *   Share GPU memory across processes on the same node.
 *   cudaIpcGetMemHandle / cudaIpcOpenMemHandle.
 *
 * MPS (Multi-Process Service):
 *   Multiple CPU processes share a single GPU context.
 *   Better GPU utilization for small / bursty kernels.
 *
 * MIG (Multi-Instance GPU):
 *   Partition one GPU into multiple isolated instances (A100/A30/H100).
 *   Each instance has dedicated SM, memory, cache, bandwidth.
 */

/* ------------------------------------------------------------------------
 * GPU Topology — GPU 拓扑查询
 * ------------------------------------------------------------------------
 */

/**
 * Query the number of GPUs in the system.
 */
int gpu_count(void);

/**
 * Get the PCIe/NVLink path type between two GPUs.
 * Uses cudaDeviceGetP2PAttribute and nvml for NVLink detection.
 * @return 0=through PCIe bridge, 1=P2P over PCIe, 2=NVLink, -1=error
 */
int gpu_link_type(int dev_a, int dev_b);

/**
 * Print the full GPU topology matrix (all pairs).
 */
cudaError_t gpu_topology_dump(void);

/**
 * Test inter-GPU bandwidth for a given transfer size.
 * @param bytes      transfer size per iteration
 * @param iterations number of transfers to average
 * @param gbps       [out] bandwidth result in GB/s
 */
cudaError_t gpu_p2p_bandwidth(
    int    dev_a,
    int    dev_b,
    size_t bytes,
    int    iterations,
    float *gbps);

/* ------------------------------------------------------------------------
 * Peer-to-Peer (P2P) Direct Access — GPU 间直接访问
 * ------------------------------------------------------------------------
 * cudaDeviceEnablePeerAccess(peerDevice, flags)
 * cudaDeviceCanAccessPeer(&can, myDevice, peerDevice)
 *
 * Enables: kernel on dev0 reads/writes dev1's memory directly.
 * Requires: both GPUs on same PCIe root complex or connected via NVLink.
 */

/**
 * Enable peer access between two GPUs.
 * @return cudaSuccess if P2P is available and enabled
 */
cudaError_t p2p_enable(int dev_a, int dev_b);

/**
 * Disable peer access between GPUs.
 */
cudaError_t p2p_disable(int dev_a, int dev_b);

/**
 * Check if P2P is possible between two devices.
 */
int p2p_is_possible(int dev_a, int dev_b);

/* ------------------------------------------------------------------------
 * CUDA IPC — 进程间 GPU 内存共享
 * ------------------------------------------------------------------------
 */

typedef struct {
    char handle[64];  /* cudaIpcMemHandle_t serialized */
    size_t size;
} GpuIpcExport;

/**
 * Export a device pointer for sharing with another process.
 * The calling process must keep the memory allocated until imported.
 */
cudaError_t ipc_export(void *dev_ptr, GpuIpcExport *exp);

/**
 * Import a shared device pointer from another process.
 */
cudaError_t ipc_import(void **dev_ptr, const GpuIpcExport *exp);

/**
 * Close an imported IPC memory handle.
 */
cudaError_t ipc_close(void *dev_ptr);

/* ------------------------------------------------------------------------
 * GPU-Aware MPI Helpers — GPU 感知 MPI 辅助
 * ------------------------------------------------------------------------
 * These functions assume an MPI implementation that supports CUDA buffers
 * directly (no explicit staging needed). They provide wrappers for
 * common patterns.
 */

#ifdef USE_MPI

/**
 * Allocate device buffer for MPI communication.
 * Registers the buffer so MPI library can use it directly.
 */
cudaError_t mpi_device_buffer_alloc(void **d_buf, size_t bytes);

/**
 * Synchronize: ensure all GPU operations complete before MPI send/recv.
 * (Wraps cudaDeviceSynchronize or cudaStreamSynchronize.)
 */
cudaError_t mpi_device_sync(void);

/**
 * Reduce (sum) across multiple GPUs on the same node using P2P.
 * Each GPU has a partial result in d_partial[dev]; result goes to d_result on dev_0.
 */
cudaError_t mpi_intra_node_p2p_reduce(
    float *d_result,
    float *d_partial,
    int    count,
    int    num_gpus);

#else
/* Fallback implementations when USE_MPI is not defined */

static inline cudaError_t mpi_device_buffer_alloc(void **d_buf, size_t bytes)
{
    (void)d_buf; (void)bytes;
    return cudaErrorNotSupported;
}

static inline cudaError_t mpi_device_sync(void)
{
    return cudaErrorNotSupported;
}

static inline cudaError_t mpi_intra_node_p2p_reduce(
    float *d_result, float *d_partial, int count, int num_gpus)
{
    (void)d_result; (void)d_partial; (void)count; (void)num_gpus;
    return cudaErrorNotSupported;
}

#endif /* USE_MPI */

/* ------------------------------------------------------------------------
 * MPS / MIG Info — 多进程服务 / 多实例 GPU
 * ------------------------------------------------------------------------
 */

/**
 * Print MPS and MIG status for all GPUs.
 */
cudaError_t mps_mig_status(void);

/**
 * Get the MIG instance count for a device.
 * Returns 0 if MIG is not enabled or not supported.
 */
int mig_instance_count(int device);

/* ------------------------------------------------------------------------
 * Ring Allreduce — 环状全规约 (L5: Algorithm; L8: Advanced)
 * ------------------------------------------------------------------------
 * Implements the ring-based allreduce algorithm used by NCCL.
 *
 * For N GPUs, data of size S:
 *   Step 1: Scatter-Reduce   (N-1 rounds, each sends S/N)
 *   Step 2: AllGather        (N-1 rounds, each sends S/N)
 *   Total bytes per GPU: 2 × (N-1)/N × S ≈ 2S for large N
 *
 * Compared to naive tree reduce + broadcast: 2× the data, but
 * fully pipelined with no single bottleneck.
 */

/**
 * Perform a ring-based allreduce (sum) on float data across num_gpus GPUs.
 *
 * Algorithm:
 *   1. Each GPU partitions its data into N chunks.
 *   2. For chunk c (0..N-2): GPU i receives chunk (i-c-1) mod N from GPU i-1,
 *      adds to local chunk, sends to GPU i+1.
 *   3. AllGather: GPU i sends its accumulated chunk (i+1) to GPU i+1,
 *      and receives from GPU i-1.
 *
 * @param d_data     device pointer (input and output, overwritten)
 * @param count      number of float elements
 * @param num_gpus   number of GPUs in the ring
 * @return cudaSuccess or error
 */
cudaError_t ring_allreduce_sum(
    float *d_data,
    int    count,
    int    num_gpus);

/**
 * GPU-aware broadcast: device 0 sends to all other devices.
 * Uses a binary tree pattern if num_gpus > 2, or direct P2P for 2 GPUs.
 */
cudaError_t gpu_broadcast(
    void  *d_data,
    size_t bytes,
    int    root_device,
    int    num_gpus);

/**
 * GPU-aware gather: all devices send to root_device.
 * Uses P2P copies directly.
 */
cudaError_t gpu_gather(
    void  *d_send,
    void  *d_recv,    /* only valid on root_device */
    size_t bytes_per_gpu,
    int    root_device,
    int    num_gpus);

/* ------------------------------------------------------------------------
 * NUMA Affinity — NUMA 亲和性 (L3: Engineering)
 * ------------------------------------------------------------------------
 * On multi-socket systems, GPUs are attached to specific NUMA nodes.
 * For optimal performance:
 *   - Place host memory on the NUMA node closest to the GPU
 *   - Pin host threads to CPUs in the same NUMA node as the GPU
 *
 * nvidia-smi topo -m shows the NUMA affinity.
 */

/**
 * Query the NUMA node ID for a given GPU.
 * Returns -1 if NUMA information is not available.
 * Uses NVML to query the PCIe bus ID and map to NUMA node.
 */
int gpu_numa_node(int device);

/**
 * Query the closest CPU cores (by NUMA distance) for a given GPU.
 * @param device      GPU device ID
 * @param cpu_count   [out] number of CPU cores in the same NUMA node
 * @param cpu_ids     [out] array of logical CPU IDs (caller allocates, size cpu_count)
 * @param max_cpus    maximum size of cpu_ids array
 * @return cudaSuccess or error
 */
cudaError_t gpu_numa_cpus(
    int   device,
    int  *cpu_count,
    int  *cpu_ids,
    int   max_cpus);

/* ------------------------------------------------------------------------
 * Collective Communication Patterns — 集合通信模式 (L8: Advanced)
 * ------------------------------------------------------------------------
 * All-to-all communication pattern used in distributed training and
 * HPC applications (FFT, matrix transpose, MoE routing).
 */

/**
 * All-to-all personalized exchange across num_gpus GPUs using P2P.
 * Each GPU i sends send_buf[i*gpu] to GPU gpu.
 * @param send_buf  device pointer, size = num_gpus * bytes_per_gpu
 * @param recv_buf  device pointer, size = num_gpus * bytes_per_gpu
 * @param bytes_per_gpu  bytes exchanged with each peer
 * @param num_gpus  number of GPUs
 */
cudaError_t gpu_alltoall(
    void  *send_buf,
    void  *recv_buf,
    size_t bytes_per_gpu,
    int    num_gpus);

/**
 * Print a summary of the multi-GPU system configuration.
 * Includes: GPU count, NVLink topology, NUMA affinity, P2P availability.
 */
cudaError_t system_topology_summary(void);

#ifdef __cplusplus
}
#endif

#endif /* NVLINK_MPI_H */
