#include "top500_metrics.h"
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double compute_theoretical_peak(const compute_node_spec_t *node, uint64_t node_count)
{
    if (!node || node_count == 0) return 0.0;
    double cpu_flops = (double)node->sockets * (double)node->cores_per_socket *
                       node->ghz_per_core * node->flops_per_cycle * 1e9;
    double node_flops = cpu_flops;
    if (node->arch == ARCH_CPU_GPU && node->gpu_count > 0) {
        double gpu_fp64 = node->gpu_tflops_fp64;
        if (gpu_fp64 <= 0.0) {
            if (strstr(node->gpu_model, "A100")) gpu_fp64 = 9.7;
            else if (strstr(node->gpu_model, "H100")) gpu_fp64 = 34.0;
            else if (strstr(node->gpu_model, "MI250X")) gpu_fp64 = 47.9;
            else if (strstr(node->gpu_model, "MI300X")) gpu_fp64 = 81.7;
            else gpu_fp64 = 5.0;
        }
        node_flops += gpu_fp64 * (double)node->gpu_count * 1e12;
    }
    return (node_flops * (double)node_count) / 1e12;
}

double simulate_hpl_rmax(const compute_node_spec_t *node, uint64_t node_count,
                         double scale_factor)
{
    double rpeak = compute_theoretical_peak(node, node_count);
    if (scale_factor <= 0.0 || scale_factor > 1.0) scale_factor = 0.65;
    double comm_overhead = 0.0;
    if (node_count > 1) {
        double base_latency = 2.0;
        double per_node = log2((double)node_count) * base_latency * 1e-6;
        comm_overhead = 1.0 - (1.0 / (1.0 + per_node));
    }
    double efficiency = scale_factor * (1.0 - comm_overhead);
    if (efficiency < 0.1) efficiency = 0.1;
    return rpeak * efficiency;
}

double compute_efficiency(double rmax, double rpeak)
{
    if (rpeak <= 0.0) return 0.0;
    return rmax / rpeak;
}

void compute_green500(const top500_entry_t *entry, green500_metrics_t *green)
{
    if (!entry || !green) return;
    green->total_power_mw = entry->power_kw * 1000.0;
    green->gflops_per_watt = (entry->rmax_tflops * 1000.0) / entry->power_kw;
    green->pue = 1.15;
    green->cooling_overhead_kw = entry->power_kw * 0.30;
    green->renewable_percent = 0.0;
    green->carbon_g_per_kwh = 400.0;
    if (green->gflops_per_watt > 50.0) green->pue = 1.05;
    else if (green->gflops_per_watt > 25.0) green->pue = 1.10;
    if (green->gflops_per_watt > 75.0) green->renewable_percent = 50.0;
}

double simulate_hpcg_performance(const compute_node_spec_t *node, uint64_t node_count)
{
    if (!node || node_count == 0) return 0.0;
    double memory_bw = node->memory_bw_gbs;
    if (memory_bw <= 0.01) {
        memory_bw = (double)node->memory_gb * 10.0;
        if (node->arch == ARCH_CPU_GPU && node->gpu_count > 0) {
            if (strstr(node->gpu_model, "A100")) memory_bw += 1555.0 * (double)node->gpu_count;
            else if (strstr(node->gpu_model, "H100")) memory_bw += 3350.0 * (double)node->gpu_count;
        }
    }
    double per_node_hpcg = memory_bw * 0.15;
    double scale_efficiency = 1.0 / (1.0 + 0.002 * log2((double)(node_count + 1)));
    return (per_node_hpcg * (double)node_count * scale_efficiency) / 1000.0;
}

void simulate_io500(io500_metrics_t *io500, uint64_t num_nodes, double storage_bw_gbs)
{
    if (!io500) return;
    double n = (double)num_nodes;
    double bw = storage_bw_gbs > 0.0 ? storage_bw_gbs : 100.0;
    io500->ior_easy_write_gibs = bw * sqrt(n) * 0.7;
    io500->ior_easy_read_gibs  = bw * sqrt(n) * 0.85;
    io500->ior_hard_write_gibs = bw * log2(n + 1) * 0.4;
    io500->ior_hard_read_gibs  = bw * log2(n + 1) * 0.55;
    double iops_base = 50000.0 * sqrt(n);
    io500->mdtest_easy_create = iops_base * 0.90;
    io500->mdtest_easy_stat   = iops_base * 1.10;
    io500->mdtest_hard_create = iops_base * log2(n + 1) * 0.30;
    io500->mdtest_hard_stat   = iops_base * log2(n + 1) * 0.40;
    io500->find_score = iops_base * 0.20;
    double bw_score = io500->ior_easy_write_gibs + io500->ior_easy_read_gibs +
                      0.25 * (io500->ior_hard_write_gibs + io500->ior_hard_read_gibs);
    double md_score = 0.5 * (io500->mdtest_easy_create + io500->mdtest_easy_stat) +
                      2.0 * io500->find_score +
                      0.25 * (io500->mdtest_hard_create + io500->mdtest_hard_stat);
    io500->total_score = bw_score * pow(md_score, 0.5);
    io500->num_clients = num_nodes;
    io500->num_servers = (uint64_t)(n / 10.0) + 1;
}

void run_full_hpl_simulation(const compute_node_spec_t *node, uint64_t node_count,
                             const hpl_params_t *params, hpl_result_t *result)
{
    if (!node || !result) return;
    result->matrix_size = (double)(params ? params->n : 100000);
    double total_ops = (2.0 / 3.0) * pow(result->matrix_size, 3.0);
    result->total_gflops = total_ops / 1e9;
    double rpeak = compute_theoretical_peak(node, node_count);
    double rmax = simulate_hpl_rmax(node, node_count, 0.65);
    double eff = compute_efficiency(rmax, rpeak);
    if (eff < 0.02) eff = 0.02;
    double achievable = rpeak * eff;
    double tflops_ops = achievable * 1e12;
    result->elapsed_seconds = total_ops / tflops_ops;
    result->achieved_tflops = total_ops / result->elapsed_seconds / 1e12;
    result->residual_norm = (double)rand() / (double)RAND_MAX * 1e-15;
    result->passed = (result->residual_norm < 1e-14);
    result->memory_used_gb = result->matrix_size * result->matrix_size * 8.0 / 1e9;
    result->communication_pct = node_count > 1 ? 15.0 + 5.0 * log2((double)node_count) : 0.0;
    if (result->communication_pct > 50.0) result->communication_pct = 50.0;
}

void print_top500_report(const top500_entry_t *entry)
{
    if (!entry) return;
    printf("============================================================\n");
    printf("  TOP500 Report: Rank #%u\n", entry->rank);
    printf("============================================================\n");
    printf("  System:       %s\n", entry->system_name);
    printf("  Site:         %s\n", entry->site);
    printf("  Year:         %u\n", entry->year);
    printf("  Processor:    %s\n", entry->processor_model);
    printf("  Interconnect: %s\n", entry->interconnect_type);
    printf("  --------------------------------------------------------\n");
    printf("  Total Cores:  %lu\n", (unsigned long)entry->total_cores);
    printf("  Accelerators: %lu\n", (unsigned long)entry->num_accelerators);
    printf("  Memory:       %.1f TB\n", entry->total_memory_tb);
    printf("  --------------------------------------------------------\n");
    printf("  Rmax:         %.3f TFLOPS\n", entry->rmax_tflops);
    printf("  Rpeak:        %.3f TFLOPS\n", entry->rpeak_tflops);
    printf("  Efficiency:   %.2f%%\n", entry->efficiency * 100.0);
    printf("  --------------------------------------------------------\n");
    printf("  Power:        %.1f kW\n", entry->power_kw);
    printf("  Green500:     %.2f GFLOPS/W\n", entry->green500_gflops_per_watt);
    printf("  HPCG:         %.3f TFLOPS\n", entry->hpcg_tflops);
    printf("  IO500 Score:  %.1f\n", entry->io500_score);
    printf("============================================================\n");
}

void print_hpl_diagnostics(const hpl_result_t *result)
{
    if (!result) return;
    printf("--- HPL Diagnostics ---\n");
    printf("  Matrix N:    %.0f\n", result->matrix_size);
    printf("  Total Ops:   %.3f GFLOPS\n", result->total_gflops);
    printf("  Elapsed:     %.3f s\n", result->elapsed_seconds);
    printf("  Achieved:    %.6f TFLOPS\n", result->achieved_tflops);
    printf("  Residual:    %.3e\n", result->residual_norm);
    printf("  Status:      %s\n", result->passed ? "PASSED" : "FAILED");
    printf("  Memory Used: %.1f GB\n", result->memory_used_gb);
    printf("  Comm %%:      %.1f%%\n", result->communication_pct);
    printf("-----------------------\n");
}

void init_default_hpl_params(hpl_params_t *params, uint64_t matrix_size)
{
    if (!params) return;
    params->n = matrix_size;
    params->nb = 384;
    params->p = (uint32_t)sqrt((double)matrix_size / 1000.0) + 1;
    params->q = params->p;
    params->alpha = 1.0;
    params->residual_threshold = 1e-14;
    params->max_iterations = 200;
    params->use_lookahead = true;
    params->use_recursive_panel = true;
}
