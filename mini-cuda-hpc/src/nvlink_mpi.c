#include "nvlink_mpi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int gpu_count(void)
{
    int count;
    cudaError_t err;

    err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) return 0;

    return count;
}

int gpu_link_type(int dev_a, int dev_b)
{
    int can_peer;
    cudaError_t err;

    if (dev_a == dev_b) return 2;

    err = cudaDeviceCanAccessPeer(&can_peer, dev_a, dev_b);
    if (err != cudaSuccess || !can_peer)
        return 0;

    {
        int topology;
        cudaDeviceGetP2PAttribute(&topology,
            cudaDevP2PAttrPerformanceRank,
            dev_a, dev_b);

        if (topology == 0) return 2;  /* Best: NVLink direct */
    }

    return 1;  /* P2P over PCIe */
}

cudaError_t gpu_topology_dump(void)
{
    int ngpus, i, j;
    cudaError_t err;

    err = cudaGetDeviceCount(&ngpus);
    if (err != cudaSuccess) return err;

    printf("GPU Topology (%d GPUs):\n", ngpus);
    printf("      ");
    for (i = 0; i < ngpus; i++)
        printf(" GPU%-2d", i);
    printf("\n");

    for (i = 0; i < ngpus; i++) {
        printf("GPU%-2d:", i);
        for (j = 0; j < ngpus; j++) {
            int link = gpu_link_type(i, j);
            const char *label;

            if (i == j) {
                label = "  X  ";
            } else if (link == 2) {
                label = " NVL ";
            } else if (link == 1) {
                label = " P2P ";
            } else {
                label = "  -  ";
            }
            printf(" %s", label);
        }
        printf("\n");
    }

    return cudaSuccess;
}

cudaError_t gpu_p2p_bandwidth(
    int    dev_a,
    int    dev_b,
    size_t bytes,
    int    iterations,
    float *gbps)
{
    cudaError_t err;
    cudaEvent_t start, end;
    void *d_src, *d_dst;
    int current_dev;
    float ms;

    if (!gbps) return cudaErrorInvalidValue;

    if (iterations <= 0) iterations = 5;

    err = cudaGetDevice(&current_dev);
    if (err != cudaSuccess) return err;

    err = cudaSetDevice(dev_a);
    if (err != cudaSuccess) return err;

    err = cudaMalloc(&d_src, bytes);
    if (err != cudaSuccess) { cudaSetDevice(current_dev); return err; }

    err = cudaSetDevice(dev_b);
    if (err != cudaSuccess) { cudaFree(d_src); cudaSetDevice(current_dev); return err; }

    err = cudaMalloc(&d_dst, bytes);
    if (err != cudaSuccess) {
        cudaSetDevice(dev_a); cudaFree(d_src);
        cudaSetDevice(current_dev); return err;
    }

    err = cudaDeviceEnablePeerAccess(dev_a, 0);
    if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
        cudaFree(d_dst);
        cudaSetDevice(dev_a); cudaFree(d_src);
        cudaSetDevice(current_dev); return err;
    }

    err = cudaSetDevice(dev_b);
    if (err != cudaSuccess) goto cleanup;

    err = cudaDeviceEnablePeerAccess(dev_a, 0);
    if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled)
        goto cleanup;

    err = cudaEventCreate(&start);
    if (err != cudaSuccess) goto cleanup;
    err = cudaEventCreate(&end);
    if (err != cudaSuccess) { cudaEventDestroy(start); goto cleanup; }

    err = cudaEventRecord(start, 0);
    if (err != cudaSuccess) goto event_cleanup;

    {
        int i;
        for (i = 0; i < iterations; i++) {
            err = cudaMemcpyPeer(d_dst, dev_b, d_src, dev_a, bytes);
            if (err != cudaSuccess) goto event_cleanup;
        }
    }

    err = cudaEventRecord(end, 0);
    if (err != cudaSuccess) goto event_cleanup;

    err = cudaEventSynchronize(end);
    if (err != cudaSuccess) goto event_cleanup;

    cudaEventElapsedTime(&ms, start, end);

    if (ms > 0.0f)
        *gbps = (float)(bytes * iterations) / (ms / 1000.0f) / 1e9f;
    else
        *gbps = 0.0f;

event_cleanup:
    cudaEventDestroy(start);
    cudaEventDestroy(end);

cleanup:
    cudaFree(d_dst);
    cudaSetDevice(dev_a);
    cudaFree(d_src);
    cudaSetDevice(current_dev);
    return err;
}

cudaError_t p2p_enable(int dev_a, int dev_b)
{
    int can_access;
    cudaError_t err;

    err = cudaDeviceCanAccessPeer(&can_access, dev_a, dev_b);
    if (err != cudaSuccess) return err;

    if (!can_access)
        return cudaErrorPeerAccessNotSupported;

    return cudaDeviceEnablePeerAccess(dev_b, 0);
}

cudaError_t p2p_disable(int dev_a, int dev_b)
{
    (void)dev_a;
    return cudaDeviceDisablePeerAccess(dev_b);
}

int p2p_is_possible(int dev_a, int dev_b)
{
    int can;
    cudaError_t err;

    err = cudaDeviceCanAccessPeer(&can, dev_a, dev_b);
    if (err != cudaSuccess) return 0;

    return can;
}

cudaError_t ipc_export(void *dev_ptr, GpuIpcExport *exp)
{
    cudaIpcMemHandle_t handle;
    cudaError_t err;

    if (!dev_ptr || !exp) return cudaErrorInvalidValue;

    err = cudaIpcGetMemHandle(&handle, dev_ptr);
    if (err != cudaSuccess) return err;

    memset(exp->handle, 0, sizeof(exp->handle));
    memcpy(exp->handle, &handle,
        sizeof(cudaIpcMemHandle_t) < 64 ? sizeof(cudaIpcMemHandle_t) : 64);

    exp->size = 0;
    {
        cudaPointerAttributes attrs;
        err = cudaPointerGetAttributes(&attrs, dev_ptr);
        if (err == cudaSuccess) {
            exp->size = 0;
        }
    }

    return cudaSuccess;
}

cudaError_t ipc_import(void **dev_ptr, const GpuIpcExport *exp)
{
    cudaIpcMemHandle_t handle;
    cudaError_t err;

    if (!dev_ptr || !exp) return cudaErrorInvalidValue;

    memset(&handle, 0, sizeof(handle));
    memcpy(&handle, exp->handle,
        sizeof(cudaIpcMemHandle_t) < 64 ? sizeof(cudaIpcMemHandle_t) : 64);

    err = cudaIpcOpenMemHandle(dev_ptr, handle,
        cudaIpcMemLazyEnablePeerAccess);

    return err;
}

cudaError_t ipc_close(void *dev_ptr)
{
    if (!dev_ptr) return cudaErrorInvalidValue;
    return cudaIpcCloseMemHandle(dev_ptr);
}

#ifdef USE_MPI

cudaError_t mpi_device_buffer_alloc(void **d_buf, size_t bytes)
{
    return cudaMalloc(d_buf, bytes);
}

cudaError_t mpi_device_sync(void)
{
    return cudaDeviceSynchronize();
}

cudaError_t mpi_intra_node_p2p_reduce(
    float *d_result,
    float *d_partial,
    int    count,
    int    num_gpus)
{
    int dev;
    cudaError_t err;

    if (num_gpus <= 1) {
        if (d_result != d_partial) {
            err = cudaMemcpy(d_result, d_partial,
                count * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        return cudaSuccess;
    }

    for (dev = 1; dev < num_gpus; dev++) {
        err = p2p_enable(0, dev);
        if (err != cudaSuccess) return err;
    }

    err = cudaSetDevice(0);
    if (err != cudaSuccess) return err;

    {
        int block = 256;
        int grid = (count + block - 1) / block;
        /* invoke reduce kernel here... */
        (void)grid; (void)block;
    }

    (void)d_result;
    (void)d_partial;

    return cudaErrorNotSupported;
}

#endif /* USE_MPI */

cudaError_t mps_mig_status(void)
{
    int ngpus, i;

    ngpus = gpu_count();

    printf("MPS / MIG Status (%d GPUs):\n", ngpus);
    for (i = 0; i < ngpus; i++) {
        printf("  GPU %d: MIG=%s, MPS=%s\n", i,
               mig_is_supported(i) ? "enabled" : "disabled",
               mps_is_configured(i) ? "configured" : "not configured");
    }

    return cudaSuccess;
}

int mig_instance_count(int device)
{
    int current, count;
    cudaError_t err;

    if (!mig_is_supported(device)) return 0;

    err = cudaGetDevice(&current);
    if (err != cudaSuccess) return 0;

    err = cudaSetDevice(device);
    if (err != cudaSuccess) return 0;

    {
        int supported;
        cudaDeviceGetAttribute(&supported, cudaDevAttrMigDevice, device);
        if (!supported) { cudaSetDevice(current); return 0; }
    }

    cudaSetDevice(current);

    count = 0;

    {
        int dev;
        for (dev = 0; dev < 64; dev++) {
            cudaDeviceProp prop;
            err = cudaGetDeviceProperties(&prop, dev);
            if (err != cudaSuccess) break;
            count++;
        }
    }

    return count;
}
