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
/* Stubs when MPI is not available */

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

#ifdef __cplusplus
}
#endif

#endif /* NVLINK_MPI_H */
