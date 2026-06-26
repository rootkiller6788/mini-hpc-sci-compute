#include "top500_metrics.h"
#include <stdio.h>
#include <string.h>
#include <math.h>

static compute_node_spec_t build_frontier_node(void);
static compute_node_spec_t build_fugaku_node(void);
static compute_node_spec_t build_cpu_node(void);
static void compare_systems(const compute_node_spec_t *specs, const char **names,
                            uint64_t *counts, uint32_t num_systems);
static void run_benchmark_suite(const compute_node_spec_t *node, uint64_t node_count,
                                 const char *system_name);

int main(void)
{
    printf("\n");
    printf("  mini-supercomputing -- TOP500 Benchmark Simulation\n");
    printf("  ===================================================\n\n");

    compute_node_spec_t frontier = build_frontier_node();
    compute_node_spec_t fugaku   = build_fugaku_node();
    compute_node_spec_t cpu_node = build_cpu_node();

    const char *names[] = { "AMD+MI250X", "Fujitsu A64FX", "Xeon 8480+" };
    compute_node_spec_t specs[] = { frontier, fugaku, cpu_node };
    uint64_t counts[] = { 9408, 158976, 50000 };

    compare_systems(specs, names, counts, 3);

    printf("\n--- Full Benchmark Suite ---\n\n");
    run_benchmark_suite(&frontier, 9408, "Frontier-class (9,408 nodes)");
    run_benchmark_suite(&fugaku, 158976, "Fugaku-class (158,976 nodes)");
    run_benchmark_suite(&cpu_node, 50000, "CPU cluster (50,000 nodes)");

    printf("\n--- Green500 Analysis ---\n\n");
    top500_entry_t entry;
    double powers[] = { 21100.0, 29899.0, 25000.0 };
    const char *sys_names[] = { "Frontier", "Fugaku", "CPU-Cluster" };
    const compute_node_spec_t *s[] = { &frontier, &fugaku, &cpu_node };
    uint64_t c[] = { 9408, 158976, 50000 };
    for (int i = 0; i < 3; i++) {
        memset(&entry, 0, sizeof(entry));
        entry.rank = (uint32_t)(i + 1);
        strncpy(entry.system_name, sys_names[i], TOP500_MAX_NAME_LEN - 1);
        entry.rmax_tflops = simulate_hpl_rmax(s[i], c[i], 0.65);
        entry.rpeak_tflops = compute_theoretical_peak(s[i], c[i]);
        entry.efficiency = compute_efficiency(entry.rmax_tflops, entry.rpeak_tflops);
        entry.power_kw = powers[i];
        entry.total_cores = s[i]->cores_per_socket * s[i]->sockets * c[i];
        entry.num_accelerators = s[i]->gpu_count * c[i];
        green500_metrics_t green;
        compute_green500(&entry, &green);
        entry.green500_gflops_per_watt = green.gflops_per_watt;
        entry.hpcg_tflops = simulate_hpcg_performance(s[i], c[i]);
        entry.hpcg_ratio = entry.rmax_tflops > 0 ?
                           entry.hpcg_tflops / entry.rmax_tflops : 0.0;
        io500_metrics_t io500;
        simulate_io500(&io500, c[i], 200.0);
        entry.io500_score = io500.total_score;
        entry.io500_bw_gibs = io500.ior_easy_read_gibs;
        entry.io500_iops_k = io500.mdtest_easy_create;
        print_top500_report(&entry);
    }

    printf("\n--- HPL Diagnostics ---\n\n");
    hpl_params_t params;
    hpl_result_t result;
    init_default_hpl_params(&params, 500000);
    run_full_hpl_simulation(&frontier, 9408, &params, &result);
    print_hpl_diagnostics(&result);
    params.n = 800000;
    run_full_hpl_simulation(&fugaku, 158976, &params, &result);
    print_hpl_diagnostics(&result);

    printf("\n--- IO500 Simulation ---\n\n");
    for (uint64_t scale = 10; scale <= 10000; scale *= 10) {
        io500_metrics_t io;
        simulate_io500(&io, scale, 200.0);
        printf("  %5lu nodes: score=%9.1f  BW(r/w)=%6.1f/%6.1f GiB/s  "
               "MD=%7.1f kIOPS  Find=%7.1f\n",
               (unsigned long)scale, io.total_score,
               io.ior_easy_read_gibs, io.ior_easy_write_gibs,
               io.mdtest_easy_create, io.find_score);
    }

    printf("\n--- HPCG vs HPL Scaling ---\n\n");
    uint64_t test_nodes[] = { 100, 1000, 10000, 100000 };
    for (int i = 0; i < 4; i++) {
        double hpl_tf  = simulate_hpl_rmax(&cpu_node, test_nodes[i], 0.65);
        double hpcg_tf = simulate_hpcg_performance(&cpu_node, test_nodes[i]);
        double ratio = hpl_tf > 0 ? hpcg_tf / hpl_tf : 0;
        printf("  %6lu nodes: HPL=%.3f TF  HPCG=%.3f TF  ratio=%.3f%%\n",
               (unsigned long)test_nodes[i], hpl_tf, hpcg_tf, ratio * 100.0);
    }

    printf("\n--- Network Impact on Rmax ---\n\n");
    compute_node_spec_t gpu_node = build_frontier_node();
    for (double scale = 0.50; scale <= 0.75; scale += 0.05) {
        double rmax = simulate_hpl_rmax(&gpu_node, 5000, scale);
        double rpeak = compute_theoretical_peak(&gpu_node, 5000);
        printf("  efficiency_factor=%.2f: Rmax=%.1f TF  Eff=%.1f%%\n",
               scale, rmax, compute_efficiency(rmax, rpeak) * 100.0);
    }

    printf("\n--- Memory Bandwidth vs Performance ---\n\n");
    compute_node_spec_t mem_node = cpu_node;
    double mem_bws[] = { 100, 200, 400, 800, 1600, 3200 };
    for (int mb = 0; mb < 6; mb++) {
        mem_node.memory_bw_gbs = mem_bws[mb];
        double hpcg = simulate_hpcg_performance(&mem_node, 1000);
        double hpl  = simulate_hpl_rmax(&mem_node, 1000, 0.65);
        printf("  MemBW=%.0f GB/s: HPL=%.1f TF  HPCG=%.3f TF  ratio=%.2f%%\n",
               mem_bws[mb], hpl, hpcg, hpl > 0 ? (hpcg/hpl)*100.0 : 0);
    }

    printf("\n--- Green500 Power Efficiency Tiers ---\n\n");
    double power_levels[] = { 500, 1000, 5000, 20000, 50000 };
    for (int p = 0; p < 5; p++) {
        top500_entry_t e;
        memset(&e, 0, sizeof(e));
        e.rmax_tflops = simulate_hpl_rmax(&gpu_node, 1000, 0.65);
        e.power_kw = power_levels[p];
        green500_metrics_t g;
        compute_green500(&e, &g);
        printf("  Power=%.0f kW: GFLOPS/W=%.2f  PUE=%.2f  renewable=%.0f%%\n",
               power_levels[p], g.gflops_per_watt, g.pue, g.renewable_percent);
    }

    printf("\n--- Architecture Comparison ---\n\n");
    compute_node_spec_t arch_nodes[5];
    const char *arch_names[] = {"CPU-only","CPU+GPU(A100)","CPU+GPU(H100)","ARM(A64FX)","Vector(NEC)"};
    double arch_peak[] = {0,0,0,0,0};
    double arch_eff[] = {0,0,0,0,0};

    memset(&arch_nodes[0], 0, sizeof(compute_node_spec_t));
    arch_nodes[0].arch = ARCH_CPU_ONLY; arch_nodes[0].sockets = 2; arch_nodes[0].cores_per_socket = 64;
    arch_nodes[0].ghz_per_core = 2.5; arch_nodes[0].flops_per_cycle = 32.0; arch_nodes[0].memory_bw_gbs = 500;

    memset(&arch_nodes[1], 0, sizeof(compute_node_spec_t));
    arch_nodes[1] = frontier;

    memset(&arch_nodes[2], 0, sizeof(compute_node_spec_t));
    arch_nodes[2] = frontier; strcpy(arch_nodes[2].gpu_model, "H100"); arch_nodes[2].gpu_tflops_fp64 = 34.0;

    memset(&arch_nodes[3], 0, sizeof(compute_node_spec_t));
    arch_nodes[3].arch = ARCH_ARM_BASED; arch_nodes[3].sockets = 1; arch_nodes[3].cores_per_socket = 48;
    arch_nodes[3].ghz_per_core = 2.2; arch_nodes[3].flops_per_cycle = 16.0; arch_nodes[3].memory_bw_gbs = 1024;

    memset(&arch_nodes[4], 0, sizeof(compute_node_spec_t));
    arch_nodes[4].arch = ARCH_VECTOR_ENGINE; arch_nodes[4].sockets = 1; arch_nodes[4].cores_per_socket = 8;
    arch_nodes[4].ghz_per_core = 1.6; arch_nodes[4].flops_per_cycle = 32.0; arch_nodes[4].memory_bw_gbs = 1200;

    printf("  %-20s  %10s  %9s  %5s\n", "Architecture", "Rpeak(TF)", "Rmax(TF)", "Eff%");
    for (int i = 0; i < 5; i++) {
        uint64_t n = (i == 0 || i == 4) ? 10000 : 2000;
        arch_peak[i] = compute_theoretical_peak(&arch_nodes[i], n);
        arch_eff[i] = simulate_hpl_rmax(&arch_nodes[i], n, 0.65);
        printf("  %-20s  %10.1f  %9.1f  %5.1f\n",
               arch_names[i], arch_peak[i], arch_eff[i],
               compute_efficiency(arch_eff[i], arch_peak[i]) * 100.0);
    }

    printf("\n  Benchmark simulation complete.\n\n");
    return 0;
}

static compute_node_spec_t build_frontier_node(void)
{
    compute_node_spec_t n;
    memset(&n, 0, sizeof(n));
    n.arch = ARCH_CPU_GPU;
    n.sockets = 1;
    n.cores_per_socket = 64;
    n.ghz_per_core = 2.0;
    n.flops_per_cycle = 16.0;
    n.simd_width = 256;
    n.gpu_count = 4;
    strcpy(n.gpu_model, "MI250X");
    n.gpu_tflops_fp64 = 47.9;
    n.memory_gb = 512;
    n.memory_bw_gbs = 3200.0;
    n.network_ports = 4;
    n.network_speed_gbps = 200.0;
    n.power_consumption_w = 2100.0;
    return n;
}

static compute_node_spec_t build_fugaku_node(void)
{
    compute_node_spec_t n;
    memset(&n, 0, sizeof(n));
    n.arch = ARCH_ARM_BASED;
    n.sockets = 1;
    n.cores_per_socket = 48;
    n.ghz_per_core = 2.2;
    n.flops_per_cycle = 16.0;
    n.simd_width = 512;
    n.gpu_count = 0;
    n.gpu_tflops_fp64 = 0.0;
    n.memory_gb = 32;
    n.memory_bw_gbs = 1024.0;
    n.network_ports = 1;
    n.network_speed_gbps = 6.7;
    n.power_consumption_w = 190.0;
    return n;
}

static compute_node_spec_t build_cpu_node(void)
{
    compute_node_spec_t n;
    memset(&n, 0, sizeof(n));
    n.arch = ARCH_CPU_ONLY;
    n.sockets = 2;
    n.cores_per_socket = 56;
    n.ghz_per_core = 2.0;
    n.flops_per_cycle = 32.0;
    n.simd_width = 512;
    n.gpu_count = 0;
    n.gpu_tflops_fp64 = 0.0;
    n.memory_gb = 256;
    n.memory_bw_gbs = 400.0;
    n.network_ports = 1;
    n.network_speed_gbps = 200.0;
    n.power_consumption_w = 350.0;
    return n;
}

static void compare_systems(const compute_node_spec_t *specs, const char **names,
                            uint64_t *counts, uint32_t num_systems)
{
    printf("  %-20s  %10s  %9s  %5s  %8s  %7s\n",
           "System", "Rpeak(TF)", "Rmax(TF)", "Eff%", "HPCG(TF)", "Green500");
    printf("  %-20s  %10s  %9s  %5s  %8s  %7s\n",
           "--------------------", "----------", "---------", "-----", "--------", "-------");
    for (uint32_t i = 0; i < num_systems; i++) {
        double rpeak = compute_theoretical_peak(&specs[i], counts[i]);
        double rmax  = simulate_hpl_rmax(&specs[i], counts[i], 0.65);
        double eff   = compute_efficiency(rmax, rpeak);
        double hpcg  = simulate_hpcg_performance(&specs[i], counts[i]);
        double g_w   = rmax * 1000.0 /
                       (specs[i].power_consumption_w * (double)counts[i] / 1000.0);
        printf("  %-20s  %10.1f  %9.1f  %5.1f  %8.1f  %7.1f\n",
               names[i], rpeak, rmax, eff * 100.0, hpcg, g_w);
    }
}

static void run_benchmark_suite(const compute_node_spec_t *node, uint64_t node_count,
                                 const char *system_name)
{
    printf("  [%s]\n", system_name);
    double rpeak = compute_theoretical_peak(node, node_count);
    double rmax  = simulate_hpl_rmax(node, node_count, 0.65);
    double eff   = compute_efficiency(rmax, rpeak);
    double hpcg  = simulate_hpcg_performance(node, node_count);
    printf("    Rpeak=%9.1f TF  Rmax=%9.1f TF  Eff=%5.1f%%  HPCG=%8.2f TF\n",
           rpeak, rmax, eff * 100.0, hpcg);
    hpl_params_t p;
    uint64_t mat_size = node_count > 10000 ? 800000 :
                        node_count > 1000  ? 500000 : 200000;
    init_default_hpl_params(&p, mat_size);
    hpl_result_t r;
    run_full_hpl_simulation(node, node_count, &p, &r);
    printf("    HPL(N=%.0f): %.3f TF in %.1f s  residual=%.2e  %s\n",
           r.matrix_size, r.achieved_tflops, r.elapsed_seconds,
           r.residual_norm, r.passed ? "PASS" : "FAIL");
    io500_metrics_t io;
    simulate_io500(&io, node_count, 200.0);
    printf("    IO500: score=%.1f  easy(R/W)=%.1f/%.1f GiB/s\n\n",
           io.total_score, io.ior_easy_read_gibs, io.ior_easy_write_gibs);
}
