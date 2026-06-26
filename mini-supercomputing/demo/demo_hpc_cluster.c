#include "hpc_cluster.h"
#include "slurm_scheduler.h"
#include "top500_metrics.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static void demo_cluster_build(hpc_cluster_t *cluster);
static void demo_module_management(hpc_cluster_t *cluster);
static void demo_provisioning(hpc_cluster_t *cluster);
static void demo_storage_setup(hpc_cluster_t *cluster);
static void demo_workload_simulation(hpc_cluster_t *cluster,
                                     slurm_controller_t *ctrl);
static void demo_monitoring(hpc_cluster_t *unused);
static void demo_benchmark_integration(hpc_cluster_t *cluster);

int main(void)
{
    printf("\n");
    printf("  ================================================================\n");
    printf("    mini-supercomputing -- HPC Cluster Demo\n");
    printf("  ================================================================\n\n");

    hpc_cluster_t cluster;
    cluster_init(&cluster, "MiniHPC-001");

    demo_cluster_build(&cluster);

    demo_module_management(&cluster);

    demo_provisioning(&cluster);

    demo_storage_setup(&cluster);

    slurm_controller_t ctrl;
    slurm_init(&ctrl);
    slurm_add_partition(&ctrl, "compute",   cluster.node_count,
                         cluster_available_cores(&cluster),
                         (cluster.node_count > 0 ? cluster.nodes[0].memory_gb : 64) *
                         cluster.node_count, 1440, SCHED_BACKFILL);
    slurm_add_partition(&ctrl, "gpu",  cluster.node_count / 2,
                         cluster_available_cores(&cluster) / 2,
                         (cluster.node_count > 0 ? cluster.nodes[0].memory_gb : 64) *
                         cluster.node_count / 2, 720, SCHED_FAIRSHARE);
    slurm_add_partition(&ctrl, "debug",  4, 64, 512, 30, SCHED_FIFO);
    slurm_add_partition(&ctrl, "visualization", 2, 32, 256, 120, SCHED_FIFO);
    printf("  Scheduler partitions configured.\n\n");

    demo_workload_simulation(&cluster, &ctrl);

    demo_monitoring(&cluster);

    demo_benchmark_integration(&cluster);

    printf("\n  HPC Cluster demo complete.\n\n");
    return 0;
}

static void demo_cluster_build(hpc_cluster_t *cluster)
{
    printf("--- Building Cluster Topology ---\n\n");

    cluster_add_node(cluster, "login001",  NODE_LOGIN,        16,   64, 2.5);
    cluster_add_node(cluster, "login002",  NODE_LOGIN,        16,   64, 2.5);
    cluster_add_node(cluster, "mgmt001",   NODE_MANAGEMENT,    8,   32, 2.0);
    cluster_add_node(cluster, "storage01", NODE_STORAGE,       8,  128, 2.0);
    cluster_add_node(cluster, "storage02", NODE_STORAGE,       8,  128, 2.0);

    for (int i = 1; i <= 48; i++) {
        char hostname[32];
        snprintf(hostname, sizeof(hostname), "compute%03d", i);
        cluster_add_node(cluster, hostname, NODE_COMPUTE, 64, 256, 2.4);
    }

    for (int i = 1; i <= 16; i++) {
        char hostname[32];
        snprintf(hostname, sizeof(hostname), "gpu%03d", i);
        cluster_add_gpu_node(cluster, hostname, 64, 512, 2.25, 4, "NVIDIA A100");
    }

    cluster_add_node(cluster, "fat001",    NODE_FAT,         128,  2048, 2.1);
    cluster_add_node(cluster, "fat002",    NODE_FAT,         128,  2048, 2.1);
    cluster_add_node(cluster, "viz001",    NODE_VISUALIZATION, 32,  256, 2.5);

    cluster_configure_interconnect(cluster, INTERCONNECT_IB_HDR,
                                    TOPO_FAT_TREE, 200.0);

    cluster->interconnect.num_leaf_switches = 3;
    cluster->interconnect.num_spine_switches = 2;
    cluster->interconnect.num_switches = 5;

    printf("  Cluster '%s' built: %lu nodes total\n",
           cluster->cluster_name, (unsigned long)cluster->node_count);
    cluster_print_summary(cluster);
    printf("\n");
}

static void demo_module_management(hpc_cluster_t *cluster)
{
    printf("--- Environment Modules (Lmod) ---\n\n");

    module_load(cluster, "gcc",         "12.3.0");
    module_load(cluster, "openmpi",     "4.1.5");
    module_load(cluster, "cuda",        "12.2");
    module_load(cluster, "fftw",        "3.3.10");
    module_load(cluster, "hdf5",        "1.14.2");
    module_load(cluster, "netcdf",      "4.9.2");
    module_load(cluster, "python",      "3.11.5");
    module_load(cluster, "cmake",       "3.27.6");
    module_load(cluster, "boost",       "1.83.0");
    module_load(cluster, "intel-mkl",   "2023.2.0");
    module_load(cluster, "petsc",       "3.20.0");
    module_load(cluster, "trilinos",    "14.4.0");

    module_list(cluster);

    module_unload(cluster, "gcc");
    module_load(cluster, "gcc", "13.2.0");
    printf("  Swapped gcc from 12.3.0 to 13.2.0\n");

    module_swap(cluster, "openmpi", "mpich", "4.2.0");
    printf("  Swapped openmpi for mpich\n");

    printf("\n  Module states:\n");
    printf("    gcc loaded:      %s\n", module_is_loaded(cluster, "gcc") ? "yes" : "no");
    printf("    mpich loaded:    %s\n", module_is_loaded(cluster, "mpich") ? "yes" : "no");
    printf("    openmpi loaded:  %s\n", module_is_loaded(cluster, "openmpi") ? "yes" : "no");
    printf("    cuda loaded:     %s\n", module_is_loaded(cluster, "cuda") ? "yes" : "no");
    printf("\n");
}

static void demo_provisioning(hpc_cluster_t *cluster)
{
    printf("--- Node Provisioning ---\n\n");

    cluster_configure_provisioning(cluster, PROVISIONER_XCAT,
                                    "Rocky Linux 9.2 (x86_64)");
    cluster_provision(cluster);

    printf("  OS Image:   %s\n", cluster->provisioning.os_image);
    printf("  Boot:       %s\n", cluster->provisioning.boot_protocol);
    printf("  Timeout:    %u s\n", cluster->provisioning.provision_timeout_s);
    printf("  Stateless:  %s\n", cluster->provisioning.stateless ? "yes" : "no");
    printf("\n");
}

static void demo_storage_setup(hpc_cluster_t *cluster)
{
    printf("--- Storage Configuration ---\n\n");

    cluster_configure_storage(cluster, FS_LUSTRE, 2000, 500.0);
    printf("  Primary: Lustre (2 PB, 500 GB/s)\n");
    printf("    MDS: %u  OSS: %u  OST: %u\n",
           cluster->storage.num_mds, cluster->storage.num_oss,
           cluster->storage.num_ost);
    printf("    Stripe: %u x %lu MB\n",
           cluster->storage.stripe_count,
           (unsigned long)(cluster->storage.stripe_size_mb));

    cluster->storage.burst_buffer_enabled = true;
    cluster->storage.burst_buffer_size_tb = 50;
    cluster->storage.burst_buffer_bw_gbs = 80.0;
    cluster->storage.flash_enabled = true;
    cluster->storage.flash_cache_tb = 10;
    printf("  Burst Buffer: %lu TB (NVMe, %.1f GB/s)\n",
           (unsigned long)cluster->storage.burst_buffer_size_tb,
           cluster->storage.burst_buffer_bw_gbs);
    printf("  Flash Cache: %lu TB\n",
           (unsigned long)cluster->storage.flash_cache_tb);
    printf("\n");
}

static void demo_workload_simulation(hpc_cluster_t *cluster,
                                     slurm_controller_t *ctrl)
{
    printf("--- Workload Simulation ---\n\n");

    const char *job_names[] = {
        "md_sim_10K", "cfd_large", "genome_seq",
        "weather_WRF", "ai_train_gpt", "qchem_dft",
        "seismic_proc", "cryo_em_recon", "plasma_fusion",
        "cosmo_sim", "protein_fold", "climate_cesm"
    };
    const char *partitions[] = {
        "compute", "compute", "compute",
        "compute", "gpu", "compute",
        "compute", "gpu", "compute",
        "compute", "gpu", "compute"
    };
    uint64_t nodes_req[] = { 16, 32, 8, 24, 8, 12, 4, 2, 48, 64, 4, 32 };
    uint64_t tasks_req[]  = { 128, 512, 64, 384, 64, 96, 16, 8, 768, 1024, 16, 256 };
    uint64_t time_req[]   = { 240, 720, 480, 360, 480, 120, 60, 30, 360, 720, 240, 1440 };
    uint64_t mem_req[]    = { 131072, 262144, 524288, 65536, 262144, 65536,
                              32768, 65536, 65536, 131072, 65536, 131072 };

    for (int i = 0; i < 12; i++) {
        slurm_job_t *j = slurm_job_create(ctrl, job_names[i], partitions[i],
                                           nodes_req[i], tasks_req[i], 1,
                                           mem_req[i], time_req[i]);
        if (j) {
            slurm_job_submit(ctrl, j);
        }
    }

    slurm_print_queue(ctrl);
    printf("\n  Running scheduler...\n");
    slurm_schedule(ctrl);
    slurm_print_queue(ctrl);
    printf("\n  Simulating 30 cycles...\n");
    slurm_simulate(ctrl, 30);
    slurm_print_queue(ctrl);
    printf("\n");
}

static void demo_monitoring(hpc_cluster_t *cluster)
{
    printf("--- Cluster Monitoring ---\n\n");

    double loads[] = { 0.12, 0.05, 0.01, 0.45, 0.38,
                       0.85, 0.92, 0.73, 0.15, 0.99,
                       0.55, 0.62, 0.88, 0.91, 0.47,
                       0.33, 0.05, 0.72, 0.19, 0.66,
                       0.28, 0.81, 0.94, 0.43, 0.37 };
    for (uint64_t i = 0; i < cluster->node_count && i < 25; i++) {
        cluster->nodes[i].cpu_load = loads[i];
        cluster->nodes[i].allocated = (loads[i] > 0.6);
    }

    cluster_health_check(cluster);

    printf("\n  Summary:\n");
    printf("    Total cores:       %lu\n",
           (unsigned long)(cluster->node_count > 0
           ? cluster->nodes[0].cores * cluster->node_count : 0));
    printf("    Available cores:   %lu\n",
           (unsigned long)cluster_available_cores(cluster));
    printf("    Peak TFLOPS:       %.3f\n",
           cluster_compute_peak_tflops(cluster));
    printf("    Interconnect BW:   %.1f Gbps\n",
           cluster->interconnect.link_speed_gbps);
    printf("\n");
}

static void demo_benchmark_integration(hpc_cluster_t *cluster)
{
    printf("--- Benchmark Integration ---\n\n");

    if (cluster->node_count == 0) return;

    compute_node_spec_t node_spec;
    memset(&node_spec, 0, sizeof(node_spec));

    node_spec.sockets = 2;
    node_spec.cores_per_socket = 32;
    node_spec.ghz_per_core = 2.4;
    node_spec.flops_per_cycle = 16.0;
    node_spec.memory_gb = 256;
    node_spec.memory_bw_gbs = 400.0;

    uint64_t gpu_count = 0;
    for (uint64_t i = 0; i < cluster->node_count; i++) {
        if (cluster->nodes[i].role == NODE_GPU)
            gpu_count++;
    }
    if (gpu_count > 0) {
        node_spec.arch = ARCH_CPU_GPU;
        node_spec.gpu_count = 4;
        strcpy(node_spec.gpu_model, "A100");
        node_spec.gpu_tflops_fp64 = 9.7;
    }

    uint64_t total_nodes = cluster->node_count;
    double rpeak = compute_theoretical_peak(&node_spec, total_nodes);
    double rmax  = simulate_hpl_rmax(&node_spec, total_nodes, 0.65);
    double eff   = compute_efficiency(rmax, rpeak);
    double hpcg  = simulate_hpcg_performance(&node_spec, total_nodes);

    printf("  Cluster Benchmark Estimates:\n");
    printf("    Rpeak:  %10.1f TFLOPS\n", rpeak);
    printf("    Rmax:   %10.1f TFLOPS\n", rmax);
    printf("    Eff:    %10.1f%%\n", eff * 100.0);
    printf("    HPCG:   %10.2f TFLOPS\n", hpcg);
    printf("    Ratio:  %10.3f%% (HPCG/Rmax)\n",
           rmax > 0 ? (hpcg / rmax) * 100.0 : 0.0);

    io500_metrics_t io;
    simulate_io500(&io, total_nodes, cluster->storage.aggregate_bw_gbs);
    printf("    IO500:  %10.1f (score)\n", io.total_score);

    printf("\n  Power estimate: %.1f MW\n",
           (double)total_nodes * (gpu_count > 0 ? 1.5 : 0.4) / 1000.0);
    printf("\n");
}
