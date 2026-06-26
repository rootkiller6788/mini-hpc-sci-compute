#ifndef HPC_CLUSTER_H
#define HPC_CLUSTER_H

#include <stdint.h>
#include <stdbool.h>

#define HPC_MAX_NODENAME     64
#define HPC_MAX_PARTITION    32
#define HPC_MAX_MODULE_NAME  64
#define HPC_MAX_MODULES      128
#define HPC_MAX_NODES       8192

typedef enum {
    NODE_LOGIN,
    NODE_COMPUTE,
    NODE_MANAGEMENT,
    NODE_STORAGE,
    NODE_GPU,
    NODE_FAT,
    NODE_VISUALIZATION
} node_role_t;

typedef enum {
    INTERCONNECT_ETH_1G,
    INTERCONNECT_ETH_10G,
    INTERCONNECT_ETH_25G,
    INTERCONNECT_ETH_100G,
    INTERCONNECT_IB_FDR,
    INTERCONNECT_IB_EDR,
    INTERCONNECT_IB_HDR,
    INTERCONNECT_IB_NDR,
    INTERCONNECT_IB_XDR,
    INTERCONNECT_OMNI_PATH,
    INTERCONNECT_SLINGSHOT,
    INTERCONNECT_CUSTOM
} interconnect_type_t;

typedef enum {
    TOPO_FAT_TREE,
    TOPO_DRAGONFLY,
    TOPO_MESH,
    TOPO_TORUS,
    TOPO_HYPERCUBE,
    TOPO_DRAGONFLY_PLUS
} topology_type_t;

typedef enum {
    FS_NFS,
    FS_LUSTRE,
    FS_GPFS,
    FS_BEEGFS,
    FS_WEKAFS,
    FS_DAOS,
    FS_LOCAL_SSD
} storage_fs_type_t;

typedef enum {
    PROVISIONER_NONE,
    PROVISIONER_XCAT,
    PROVISIONER_WAREWULF,
    PROVISIONER_BRIGHT,
    PROVISIONER_ANSIBLE,
    PROVISIONER_PUPPET
} provisioner_type_t;

typedef struct {
    char            hostname[HPC_MAX_NODENAME];
    node_role_t     role;
    uint64_t        cores;
    uint64_t        memory_gb;
    uint64_t        gpus;
    double          cpu_ghz;
    interconnect_type_t nic_type;
    double          nic_speed_gbps;
    bool            online;
    bool            allocated;
    uint64_t        running_jobs;
    double          cpu_load;
} hpc_node_t;

typedef struct {
    topology_type_t     topology;
    interconnect_type_t fabric;
    double              link_speed_gbps;
    double              bisection_bw_tbps;
    double              injection_bw_gbps;
    uint32_t            num_switches;
    uint32_t            num_leaf_switches;
    uint32_t            num_spine_switches;
    uint32_t            ports_per_switch;
    double              latency_us;
    bool                rdma_enabled;
    bool                sharp_enabled;
    bool                adaptive_routing;
} interconnect_config_t;

typedef struct {
    storage_fs_type_t   fs_type;
    uint64_t            total_capacity_tb;
    double              aggregate_bw_gbs;
    uint32_t            num_mds;
    uint32_t            num_oss;
    uint32_t            num_ost;
    uint64_t            stripe_size_mb;
    uint32_t            stripe_count;
    bool                burst_buffer_enabled;
    uint64_t            burst_buffer_size_tb;
    double              burst_buffer_bw_gbs;
    bool                flash_enabled;
    uint64_t            flash_cache_tb;
} storage_config_t;

typedef struct {
    char            name[HPC_MAX_MODULE_NAME];
    char            version[HPC_MAX_MODULE_NAME];
    char            category[HPC_MAX_MODULE_NAME];
    bool            loaded;
    char            path[256];
    char            description[128];
} environment_module_t;

typedef struct {
    provisioner_type_t  provisioner;
    char                os_image[64];
    bool                diskful;
    bool                stateless;
    char                boot_protocol[8];
    uint32_t            provision_timeout_s;
} provisioning_config_t;

typedef struct {
    char                    cluster_name[64];
    uint64_t                total_nodes;
    hpc_node_t              nodes[HPC_MAX_NODES];
    uint64_t                node_count;
    interconnect_config_t   interconnect;
    storage_config_t        storage;
    provisioning_config_t   provisioning;
    environment_module_t    modules[HPC_MAX_MODULES];
    uint32_t                module_count;
    char                    scheduler[16];
    char                    mpi_distribution[32];
} hpc_cluster_t;

void    cluster_init(hpc_cluster_t *cluster, const char *name);
void    cluster_add_node(hpc_cluster_t *cluster, const char *hostname, node_role_t role,
                         uint64_t cores, uint64_t memory_gb, double cpu_ghz);
void    cluster_add_gpu_node(hpc_cluster_t *cluster, const char *hostname,
                             uint64_t cores, uint64_t memory_gb, double cpu_ghz,
                             uint64_t gpus, const char *gpu_model);
void    cluster_configure_interconnect(hpc_cluster_t *cluster, interconnect_type_t type,
                                       topology_type_t topo, double link_speed_gbps);
void    cluster_configure_storage(hpc_cluster_t *cluster, storage_fs_type_t fs,
                                  uint64_t capacity_tb, double bw_gbs);
void    cluster_configure_provisioning(hpc_cluster_t *cluster, provisioner_type_t prov,
                                       const char *os_image);
bool    cluster_provision(hpc_cluster_t *cluster);
void    module_load(hpc_cluster_t *cluster, const char *name, const char *version);
void    module_unload(hpc_cluster_t *cluster, const char *name);
bool    module_is_loaded(const hpc_cluster_t *cluster, const char *name);
void    module_list(const hpc_cluster_t *cluster);
void    module_swap(hpc_cluster_t *cluster, const char *old_name,
                    const char *new_name, const char *new_version);
void    cluster_print_topology(const hpc_cluster_t *cluster);
void    cluster_print_summary(const hpc_cluster_t *cluster);
double  cluster_compute_peak_tflops(const hpc_cluster_t *cluster);
uint64_t cluster_available_cores(const hpc_cluster_t *cluster);
void    cluster_health_check(const hpc_cluster_t *cluster);

#endif
