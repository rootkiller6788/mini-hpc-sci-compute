#include "hpc_cluster.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

void cluster_init(hpc_cluster_t *cluster, const char *name)
{
    if (!cluster) return;
    memset(cluster, 0, sizeof(hpc_cluster_t));
    strncpy(cluster->cluster_name, name ? name : "unnamed", sizeof(cluster->cluster_name) - 1);
    strcpy(cluster->scheduler, "slurm");
    strcpy(cluster->mpi_distribution, "openmpi");
    cluster->interconnect.topology = TOPO_FAT_TREE;
    cluster->interconnect.fabric = INTERCONNECT_IB_HDR;
}

void cluster_add_node(hpc_cluster_t *cluster, const char *hostname, node_role_t role,
                      uint64_t cores, uint64_t memory_gb, double cpu_ghz)
{
    if (!cluster || !hostname || cluster->node_count >= HPC_MAX_NODES) return;
    hpc_node_t *n = &cluster->nodes[cluster->node_count];
    memset(n, 0, sizeof(hpc_node_t));
    strncpy(n->hostname, hostname, HPC_MAX_NODENAME - 1);
    n->role = role;
    n->cores = cores;
    n->memory_gb = memory_gb;
    n->cpu_ghz = cpu_ghz;
    n->gpus = 0;
    n->online = true;
    n->allocated = false;
    n->running_jobs = 0;
    n->cpu_load = 0.0;
    n->nic_type = INTERCONNECT_IB_HDR;
    n->nic_speed_gbps = 200.0;
    cluster->node_count++;
    cluster->total_nodes = cluster->node_count;
}

void cluster_add_gpu_node(hpc_cluster_t *cluster, const char *hostname,
                          uint64_t cores, uint64_t memory_gb, double cpu_ghz,
                          uint64_t gpus, const char *gpu_model)
{
    if (!cluster || !hostname || cluster->node_count >= HPC_MAX_NODES) return;
    hpc_node_t *n = &cluster->nodes[cluster->node_count];
    memset(n, 0, sizeof(hpc_node_t));
    strncpy(n->hostname, hostname, HPC_MAX_NODENAME - 1);
    n->role = NODE_GPU;
    n->cores = cores;
    n->memory_gb = memory_gb;
    n->cpu_ghz = cpu_ghz;
    n->gpus = gpus;
    n->online = true;
    n->allocated = false;
    n->running_jobs = 0;
    n->cpu_load = 0.0;
    n->nic_type = INTERCONNECT_IB_NDR;
    n->nic_speed_gbps = 400.0;
    cluster->node_count++;
    cluster->total_nodes = cluster->node_count;
    (void)gpu_model;
}

void cluster_configure_interconnect(hpc_cluster_t *cluster, interconnect_type_t type,
                                    topology_type_t topo, double link_speed_gbps)
{
    if (!cluster) return;
    cluster->interconnect.fabric = type;
    cluster->interconnect.topology = topo;
    cluster->interconnect.link_speed_gbps = link_speed_gbps;
    switch (type) {
    case INTERCONNECT_IB_HDR:
        cluster->interconnect.rdma_enabled = true;
        cluster->interconnect.sharp_enabled = true;
        cluster->interconnect.adaptive_routing = true;
        cluster->interconnect.latency_us = 1.2;
        break;
    case INTERCONNECT_IB_NDR:
        cluster->interconnect.rdma_enabled = true;
        cluster->interconnect.sharp_enabled = true;
        cluster->interconnect.adaptive_routing = true;
        cluster->interconnect.latency_us = 0.8;
        break;
    case INTERCONNECT_IB_EDR:
        cluster->interconnect.rdma_enabled = true;
        cluster->interconnect.sharp_enabled = false;
        cluster->interconnect.adaptive_routing = false;
        cluster->interconnect.latency_us = 1.5;
        break;
    case INTERCONNECT_SLINGSHOT:
        cluster->interconnect.rdma_enabled = true;
        cluster->interconnect.sharp_enabled = false;
        cluster->interconnect.adaptive_routing = true;
        cluster->interconnect.latency_us = 1.0;
        break;
    default:
        cluster->interconnect.rdma_enabled = false;
        cluster->interconnect.sharp_enabled = false;
        cluster->interconnect.adaptive_routing = false;
        cluster->interconnect.latency_us = 5.0;
        break;
    }
    cluster->interconnect.num_leaf_switches = (uint32_t)(cluster->node_count / 32) + 1;
    cluster->interconnect.num_spine_switches = cluster->interconnect.num_leaf_switches / 2 + 1;
    cluster->interconnect.num_switches = cluster->interconnect.num_leaf_switches +
                                          cluster->interconnect.num_spine_switches;
    cluster->interconnect.ports_per_switch = 64;
}

void cluster_configure_storage(hpc_cluster_t *cluster, storage_fs_type_t fs,
                                uint64_t capacity_tb, double bw_gbs)
{
    if (!cluster) return;
    cluster->storage.fs_type = fs;
    cluster->storage.total_capacity_tb = capacity_tb;
    cluster->storage.aggregate_bw_gbs = bw_gbs;
    switch (fs) {
    case FS_LUSTRE:
        cluster->storage.num_mds = 2;
        cluster->storage.num_oss = (uint32_t)(capacity_tb / 100) + 1;
        cluster->storage.num_ost = cluster->storage.num_oss * 4;
        cluster->storage.stripe_count = 4;
        cluster->storage.stripe_size_mb = 1;
        break;
    case FS_GPFS:
        cluster->storage.num_mds = 2;
        cluster->storage.num_oss = (uint32_t)(capacity_tb / 200) + 1;
        cluster->storage.num_ost = cluster->storage.num_oss;
        cluster->storage.stripe_count = 1;
        cluster->storage.stripe_size_mb = 8;
        break;
    case FS_BEEGFS:
        cluster->storage.num_mds = 2;
        cluster->storage.num_oss = (uint32_t)(capacity_tb / 50) + 1;
        cluster->storage.num_ost = cluster->storage.num_oss;
        cluster->storage.stripe_count = 2;
        cluster->storage.stripe_size_mb = 1;
        break;
    default:
        cluster->storage.num_mds = 1;
        cluster->storage.num_oss = 1;
        cluster->storage.num_ost = 1;
        cluster->storage.stripe_count = 1;
        cluster->storage.stripe_size_mb = 1;
        break;
    }
    cluster->storage.burst_buffer_enabled = false;
    cluster->storage.burst_buffer_size_tb = 0;
    cluster->storage.burst_buffer_bw_gbs = 0.0;
    cluster->storage.flash_enabled = false;
    cluster->storage.flash_cache_tb = 0;
}

void cluster_configure_provisioning(hpc_cluster_t *cluster, provisioner_type_t prov,
                                     const char *os_image)
{
    if (!cluster) return;
    cluster->provisioning.provisioner = prov;
    cluster->provisioning.diskful = false;
    cluster->provisioning.stateless = true;
    if (os_image) strncpy(cluster->provisioning.os_image, os_image,
                           sizeof(cluster->provisioning.os_image) - 1);
    switch (prov) {
    case PROVISIONER_XCAT:
        strcpy(cluster->provisioning.boot_protocol, "pxe");
        cluster->provisioning.provision_timeout_s = 300;
        break;
    case PROVISIONER_WAREWULF:
        strcpy(cluster->provisioning.boot_protocol, "pxe");
        cluster->provisioning.provision_timeout_s = 240;
        break;
    default:
        strcpy(cluster->provisioning.boot_protocol, "local");
        cluster->provisioning.provision_timeout_s = 120;
        break;
    }
}

bool cluster_provision(hpc_cluster_t *cluster)
{
    if (!cluster) return false;
    printf("[provision] PXE booting %lu nodes with %s...\n",
           (unsigned long)cluster->node_count, cluster->provisioning.boot_protocol);
    for (uint64_t i = 0; i < cluster->node_count; i++) {
        cluster->nodes[i].online = true;
    }
    printf("[provision] All nodes online.\n");
    return true;
}

void module_load(hpc_cluster_t *cluster, const char *name, const char *version)
{
    if (!cluster || !name || !version ||
        cluster->module_count >= HPC_MAX_MODULES) return;
    for (uint32_t i = 0; i < cluster->module_count; i++) {
        if (strcmp(cluster->modules[i].name, name) == 0) {
            cluster->modules[i].loaded = true;
            printf("[module] %s/%s already registered; marked loaded.\n", name, version);
            return;
        }
    }
    environment_module_t *m = &cluster->modules[cluster->module_count++];
    memset(m, 0, sizeof(environment_module_t));
    strncpy(m->name, name, HPC_MAX_MODULE_NAME - 1);
    strncpy(m->version, version, HPC_MAX_MODULE_NAME - 1);
    m->loaded = true;
    printf("[module] loaded %s/%s\n", name, version);
}

void module_unload(hpc_cluster_t *cluster, const char *name)
{
    if (!cluster || !name) return;
    for (uint32_t i = 0; i < cluster->module_count; i++) {
        if (strcmp(cluster->modules[i].name, name) == 0) {
            cluster->modules[i].loaded = false;
            printf("[module] unloaded %s\n", name);
            return;
        }
    }
}

bool module_is_loaded(const hpc_cluster_t *cluster, const char *name)
{
    if (!cluster || !name) return false;
    for (uint32_t i = 0; i < cluster->module_count; i++) {
        if (strcmp(cluster->modules[i].name, name) == 0)
            return cluster->modules[i].loaded;
    }
    return false;
}

void module_list(const hpc_cluster_t *cluster)
{
    if (!cluster) return;
    printf("Currently Loaded Modules:\n");
    uint32_t loaded = 0;
    for (uint32_t i = 0; i < cluster->module_count; i++) {
        if (cluster->modules[i].loaded) {
            printf("  %2u) %s/%s\n", ++loaded,
                   cluster->modules[i].name, cluster->modules[i].version);
        }
    }
    if (loaded == 0) printf("  (none)\n");
}

void module_swap(hpc_cluster_t *cluster, const char *old_name,
                 const char *new_name, const char *new_version)
{
    if (!cluster) return;
    module_unload(cluster, old_name);
    module_load(cluster, new_name, new_version);
}

void cluster_print_topology(const hpc_cluster_t *cluster)
{
    if (!cluster) return;
    printf("=== Cluster Topology ===\n");
    const char *topo_name[] = {"Fat-Tree","Dragonfly","Mesh","Torus","Hypercube","Dragonfly+"};
    const char *fab_name[] = {"1GbE","10GbE","25GbE","100GbE","IB-FDR","IB-EDR",
                              "IB-HDR","IB-NDR","IB-XDR","OmniPath","Slingshot","Custom"};
    printf("  Topology:   %s\n", topo_name[cluster->interconnect.topology]);
    printf("  Fabric:     %s\n", fab_name[cluster->interconnect.fabric]);
    printf("  Link Speed: %.1f Gbps\n", cluster->interconnect.link_speed_gbps);
    printf("  Latency:    %.1f us\n", cluster->interconnect.latency_us);
    printf("  Switches:   %u (leaf=%u spine=%u)\n",
           cluster->interconnect.num_switches,
           cluster->interconnect.num_leaf_switches,
           cluster->interconnect.num_spine_switches);
    printf("  RDMA:       %s\n", cluster->interconnect.rdma_enabled ? "yes" : "no");
    printf("  SHARP:      %s\n", cluster->interconnect.sharp_enabled ? "yes" : "no");
}

void cluster_print_summary(const hpc_cluster_t *cluster)
{
    if (!cluster) return;
    printf("============================================================\n");
    printf("  Cluster: %s\n", cluster->cluster_name);
    printf("============================================================\n");
    uint64_t total_cores = 0, total_gpus = 0, login_nodes = 0, compute_nodes = 0;
    uint64_t total_mem = 0;
    for (uint64_t i = 0; i < cluster->node_count; i++) {
        total_cores += cluster->nodes[i].cores;
        total_mem += cluster->nodes[i].memory_gb;
        total_gpus += cluster->nodes[i].gpus;
        if (cluster->nodes[i].role == NODE_LOGIN) login_nodes++;
        else if (cluster->nodes[i].role == NODE_COMPUTE ||
                 cluster->nodes[i].role == NODE_GPU) compute_nodes++;
    }
    printf("  Nodes:       %lu (login=%lu compute=%lu other=%lu)\n",
           (unsigned long)cluster->node_count,
           (unsigned long)login_nodes, (unsigned long)compute_nodes,
           (unsigned long)(cluster->node_count - login_nodes - compute_nodes));
    printf("  Cores:       %lu\n", (unsigned long)total_cores);
    printf("  GPUs:        %lu\n", (unsigned long)total_gpus);
    printf("  Memory:      %lu GB\n", (unsigned long)total_mem);
    printf("  Peak TFLOPS: %.3f\n", cluster_compute_peak_tflops(cluster));
    cluster_print_topology(cluster);
}

double cluster_compute_peak_tflops(const hpc_cluster_t *cluster)
{
    if (!cluster || cluster->node_count == 0) return 0.0;
    double total = 0.0;
    for (uint64_t i = 0; i < cluster->node_count; i++) {
        const hpc_node_t *n = &cluster->nodes[i];
        double node_tflops = (double)n->cores * n->cpu_ghz * 16.0 * 1e-3;
        if (n->gpus > 0) node_tflops += (double)n->gpus * 20.0;
        total += node_tflops;
    }
    return total;
}

uint64_t cluster_available_cores(const hpc_cluster_t *cluster)
{
    if (!cluster) return 0;
    uint64_t avail = 0;
    for (uint64_t i = 0; i < cluster->node_count; i++) {
        if (cluster->nodes[i].online && !cluster->nodes[i].allocated)
            avail += cluster->nodes[i].cores;
    }
    return avail;
}

void cluster_health_check(const hpc_cluster_t *cluster)
{
    if (!cluster) return;
    printf("--- Health Check ---\n");
    uint64_t online = 0, offline = 0;
    for (uint64_t i = 0; i < cluster->node_count; i++) {
        if (cluster->nodes[i].online) {
            online++;
            printf("  %-20s UP   (load=%.2f)\n",
                   cluster->nodes[i].hostname, cluster->nodes[i].cpu_load);
        } else {
            offline++;
            printf("  %-20s DOWN\n", cluster->nodes[i].hostname);
        }
    }
    printf("  %lu UP, %lu DOWN\n", (unsigned long)online, (unsigned long)offline);
}
