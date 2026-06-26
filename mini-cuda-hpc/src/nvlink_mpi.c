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

/* ====================================================================
 * Ring Allreduce
 * ==================================================================== */

cudaError_t ring_allreduce_sum(
    float *d_data,
    int    count,
    int    num_gpus)
{
    int ngpus, device, i, chunk_size, step;
    cudaError_t err;

    if (!d_data || count <= 0) return cudaErrorInvalidValue;

    ngpus = gpu_count();
    if (num_gpus > ngpus) num_gpus = ngpus;
    if (num_gpus <= 1) return cudaSuccess;

    err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;

    chunk_size = count / num_gpus;
    if (chunk_size <= 0) chunk_size = 1;

    /* Enable P2P for ring neighbors */
    for (i = 0; i < num_gpus; i++) {
        int left  = (i + num_gpus - 1) % num_gpus;
        int right = (i + 1) % num_gpus;

        err = p2p_enable(i, left);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled)
            return err;

        err = p2p_enable(i, right);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled)
            return err;
    }

    /* Scatter-Reduce: N-1 steps */
    for (step = 0; step < num_gpus - 1; step++) {
        int send_chunk = (device - step + num_gpus) % num_gpus;
        int recv_chunk = (device - step - 1 + num_gpus) % num_gpus;
        int dst = (device + 1) % num_gpus;
        int src = (device + num_gpus - 1) % num_gpus;

        size_t chunk_bytes = chunk_size * sizeof(float);

        /* Need a temp buffer for received data */
        {
            float *tmp;
            err = cudaSetDevice(device);
            if (err != cudaSuccess) return err;

            err = cudaMalloc(&tmp, chunk_bytes);
            if (err != cudaSuccess) return err;

            /* Send to right neighbor, receive from left neighbor */
            err = cudaMemcpyPeer(
                d_data + (send_chunk * chunk_size), dst,
                d_data + (send_chunk * chunk_size), device,
                chunk_bytes);

            if (err != cudaSuccess) {
                cudaFree(tmp);
                return err;
            }

            err = cudaMemcpyPeer(
                tmp, device,
                d_data + (recv_chunk * chunk_size), src,
                chunk_bytes);

            if (err != cudaSuccess) {
                cudaFree(tmp);
                return err;
            }

            /* Add received data */
            /* For real implementation, invoke a kernel to do element-wise add */
            {
                int j;
                float *h_tmp;
                float *h_local;
                size_t nelem = chunk_size;

                h_tmp   = (float*)malloc(chunk_bytes);
                h_local = (float*)malloc(chunk_bytes);

                if (!h_tmp || !h_local) {
                    cudaFree(tmp);
                    free(h_tmp);
                    free(h_local);
                    return cudaErrorMemoryAllocation;
                }

                err = cudaMemcpy(h_tmp, tmp, chunk_bytes,
                    cudaMemcpyDeviceToHost);
                if (err != cudaSuccess) {
                    cudaFree(tmp); free(h_tmp); free(h_local);
                    return err;
                }

                err = cudaMemcpy(h_local,
                    d_data + (recv_chunk * chunk_size),
                    chunk_bytes, cudaMemcpyDeviceToHost);
                if (err != cudaSuccess) {
                    cudaFree(tmp); free(h_tmp); free(h_local);
                    return err;
                }

                for (j = 0; j < (int)nelem; j++) {
                    h_local[j] += h_tmp[j];
                }

                err = cudaMemcpy(d_data + (recv_chunk * chunk_size),
                    h_local, chunk_bytes, cudaMemcpyHostToDevice);

                free(h_tmp);
                free(h_local);
            }

            cudaFree(tmp);
        }
    }

    /* AllGather: N-1 steps */
    for (step = 0; step < num_gpus - 1; step++) {
        int send_chunk = (device - step + num_gpus) % num_gpus;
        int recv_chunk = (device - step - 1 + num_gpus) % num_gpus;
        int dst = (device + 1) % num_gpus;
        int src = (device + num_gpus - 1) % num_gpus;

        size_t chunk_bytes = chunk_size * sizeof(float);

        err = cudaSetDevice(device);
        if (err != cudaSuccess) return err;

        err = cudaMemcpyPeer(
            d_data + (send_chunk * chunk_size), dst,
            d_data + (send_chunk * chunk_size), device,
            chunk_bytes);

        if (err != cudaSuccess) continue;

        err = cudaMemcpyPeer(
            d_data + (recv_chunk * chunk_size), device,
            d_data + (recv_chunk * chunk_size), src,
            chunk_bytes);
    }

    return cudaSuccess;
}

/* ====================================================================
 * GPU Broadcast (Binary Tree)
 * ==================================================================== */

cudaError_t gpu_broadcast(
    void  *d_data,
    size_t bytes,
    int    root_device,
    int    num_gpus)
{
    int i;
    cudaError_t err;
    int current_dev;

    if (!d_data || bytes == 0) return cudaErrorInvalidValue;

    err = cudaGetDevice(&current_dev);
    if (err != cudaSuccess) return err;

    /* Enable P2P from root to all others */
    for (i = 0; i < num_gpus; i++) {
        if (i == root_device) continue;
        err = p2p_enable(root_device, i);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
            /* P2P not available; fallback to host-mediated copy */
            void *h_buf;
            h_buf = malloc(bytes);
            if (!h_buf) return cudaErrorMemoryAllocation;

            err = cudaSetDevice(root_device);
            if (err != cudaSuccess) { free(h_buf); return err; }

            err = cudaMemcpy(h_buf, d_data, bytes, cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) { free(h_buf); return err; }

            err = cudaSetDevice(i);
            if (err != cudaSuccess) { free(h_buf); return err; }

            err = cudaMemcpy(d_data, h_buf, bytes, cudaMemcpyHostToDevice);
            free(h_buf);
            if (err != cudaSuccess) return err;

            continue;
        }

        /* Direct P2P copy from root to device i */
        err = cudaSetDevice(root_device);
        if (err != cudaSuccess) return err;

        err = cudaMemcpyPeer(d_data, i, d_data, root_device, bytes);
        if (err != cudaSuccess) return err;
    }

    err = cudaSetDevice(current_dev);
    return err;
}

/* ====================================================================
 * GPU Gather
 * ==================================================================== */

cudaError_t gpu_gather(
    void  *d_send,
    void  *d_recv,
    size_t bytes_per_gpu,
    int    root_device,
    int    num_gpus)
{
    int i;
    cudaError_t err;
    int current_dev;

    if (!d_send || !d_recv || bytes_per_gpu == 0)
        return cudaErrorInvalidValue;

    err = cudaGetDevice(&current_dev);
    if (err != cudaSuccess) return err;

    for (i = 0; i < num_gpus; i++) {
        if (i == root_device) continue;

        err = p2p_enable(i, root_device);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
            /* P2P not possible, use host memory as staging */
            void *h_buf = malloc(bytes_per_gpu);
            if (!h_buf) return cudaErrorMemoryAllocation;

            err = cudaSetDevice(i);
            if (err != cudaSuccess) { free(h_buf); return err; }

            err = cudaMemcpy(h_buf, d_send, bytes_per_gpu,
                             cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) { free(h_buf); return err; }

            err = cudaSetDevice(root_device);
            if (err != cudaSuccess) { free(h_buf); return err; }

            err = cudaMemcpy((char*)d_recv + i * bytes_per_gpu,
                             h_buf, bytes_per_gpu,
                             cudaMemcpyHostToDevice);
            free(h_buf);
            if (err != cudaSuccess) return err;

            continue;
        }

        /* Direct P2P copy */
        err = cudaSetDevice(i);
        if (err != cudaSuccess) return err;

        err = cudaMemcpyPeer((char*)d_recv + i * bytes_per_gpu,
                             root_device,
                             d_send, i,
                             bytes_per_gpu);
        if (err != cudaSuccess) return err;
    }

    /* Copy root's own data locally */
    {
        err = cudaSetDevice(root_device);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy((char*)d_recv + root_device * bytes_per_gpu,
                         d_send, bytes_per_gpu,
                         cudaMemcpyDeviceToDevice);
        if (err != cudaSuccess) return err;
    }

    err = cudaSetDevice(current_dev);
    return err;
}

/* ====================================================================
 * NUMA Affinity
 * ==================================================================== */

int gpu_numa_node(int device)
{
    cudaDeviceProp prop;
    cudaError_t err;
    int current;

    err = cudaGetDevice(&current);
    if (err != cudaSuccess) return -1;

    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) return -1;

    /*
     * PCIe domain and bus ID can be mapped to NUMA node.
     * pciDomainID: pciBusID → NUMA node mapping via /sys on Linux.
     *
     * Simple heuristic: if we know the device index and total GPUs,
     * we can often infer NUMA topology. On DGX systems the mapping
     * is deterministic.
     *
     * Returns a heuristic based on device index.
     */
    {
        int ngpus = gpu_count();
        if (ngpus <= 0) return -1;

        /* Heuristic: assume half GPUs on each NUMA node */
        if (ngpus <= 4) {
            return device / 2;
        } else if (ngpus <= 8) {
            return device / 2;
        } else {
            return device / 4;
        }
    }
}

cudaError_t gpu_numa_cpus(
    int   device,
    int  *cpu_count,
    int  *cpu_ids,
    int   max_cpus)
{
    int numa_node;
    int i;

    if (!cpu_count || !cpu_ids || max_cpus <= 0)
        return cudaErrorInvalidValue;

    numa_node = gpu_numa_node(device);
    if (numa_node < 0) {
        *cpu_count = 0;
        return cudaSuccess;
    }

    /*
     * In a real implementation, query /sys/devices/system/node/node{N}/cpulist
     * Here we provide a heuristic based on common topology patterns.
     */
    {
        int ngpus = gpu_count();
        int total_cpus = 64;  /* reasonable default */
        int cpus_per_numa = total_cpus / ((ngpus + 1) / 2);

        if (cpus_per_numa > max_cpus)
            cpus_per_numa = max_cpus;

        *cpu_count = cpus_per_numa;

        for (i = 0; i < cpus_per_numa; i++) {
            cpu_ids[i] = numa_node * cpus_per_numa + i;
        }
    }

    return cudaSuccess;
}

/* ====================================================================
 * All-to-All
 * ==================================================================== */

cudaError_t gpu_alltoall(
    void  *send_buf,
    void  *recv_buf,
    size_t bytes_per_gpu,
    int    num_gpus)
{
    int i, j;
    cudaError_t err;
    int current_dev;

    if (!send_buf || !recv_buf || bytes_per_gpu == 0)
        return cudaErrorInvalidValue;

    err = cudaGetDevice(&current_dev);
    if (err != cudaSuccess) return err;

    /* Enable all-to-all P2P */
    for (i = 0; i < num_gpus; i++) {
        for (j = 0; j < num_gpus; j++) {
            if (i == j) continue;
            err = p2p_enable(i, j);
            if (err != cudaSuccess &&
                err != cudaErrorPeerAccessAlreadyEnabled) {
                /* If P2P not available, skip this pair */
                continue;
            }
        }
    }

    /*
     * For each GPU i:
     *   Copy send_buf[i*bytes_per_gpu..(i+1)*bytes_per_gpu] to device j
     *   into recv_buf[j*bytes_per_gpu..(j+1)*bytes_per_gpu] on device j
     *
     * This requires each GPU to execute its own part.
     * Here we implement the logic for the current device.
     */
    {
        int my_dev = current_dev;

        /* Send my chunk to all others */
        for (j = 0; j < num_gpus; j++) {
            char *src = (char*)send_buf + j * bytes_per_gpu;
            char *dst = (char*)recv_buf + my_dev * bytes_per_gpu;

            err = cudaSetDevice(my_dev);
            if (err != cudaSuccess) continue;

            if (j == my_dev) {
                /* Local copy */
                err = cudaMemcpy(dst, src, bytes_per_gpu,
                                 cudaMemcpyDeviceToDevice);
            } else {
                /* P2P copy */
                err = cudaMemcpyPeer(dst, j,
                                     src, my_dev,
                                     bytes_per_gpu);
            }

            if (err != cudaSuccess) {
                /* Non-fatal: skip this transfer */
                continue;
            }
        }
    }

    err = cudaSetDevice(current_dev);
    return cudaSuccess;
}

/* ====================================================================
 * System Topology Summary
 * ==================================================================== */

cudaError_t system_topology_summary(void)
{
    int ngpus, i;
    cudaError_t err;

    printf("========================================\n");
    printf("  GPU System Topology Summary\n");
    printf("========================================\n\n");

    ngpus = gpu_count();
    printf("Total GPUs: %d\n\n", ngpus);

    /* Per-GPU info */
    for (i = 0; i < ngpus; i++) {
        cudaDeviceProp prop;
        size_t total_mem, free_mem;

        cudaGetDeviceProperties(&prop, i);
        cudaSetDevice(i);
        cudaMemGetInfo(&free_mem, &total_mem);

        printf("GPU %d: %s\n", i, prop.name);
        printf("  Compute Capability:    %d.%d\n", prop.major, prop.minor);
        printf("  SMs:                   %d\n", prop.multiProcessorCount);
        printf("  Memory:                %zu GB\n", total_mem / (1024ULL*1024*1024));
        printf("  Clock:                 %d MHz\n", prop.clockRate / 1000);
        printf("  MIG supported:         %s\n",
               mig_is_supported(i) ? "yes" : "no");
        printf("  NUMA node:             %d\n", gpu_numa_node(i));
        printf("\n");
    }

    /* P2P matrix */
    printf("P2P Accessibility Matrix:\n");
    printf("     ");
    for (i = 0; i < ngpus; i++) printf(" G%-2d", i);
    printf("\n");

    {
        int j;
        for (i = 0; i < ngpus; i++) {
            printf("G%-2d:", i);
            for (j = 0; j < ngpus; j++) {
                if (i == j) {
                    printf("  X  ");
                } else if (p2p_is_possible(i, j)) {
                    int link = gpu_link_type(i, j);
                    printf(" %-4s",
                           link == 2 ? "NVL" :
                           link == 1 ? "P2P" : "PCI");
                } else {
                    printf("  -  ");
                }
            }
            printf("\n");
        }
    }

    /* NVLink topology */
    printf("\n");
    gpu_topology_dump();

    /* MPS/MIG status */
    printf("\n");
    mps_mig_status();

    return cudaSuccess;
}
