#ifndef TOP500_METRICS_H
#define TOP500_METRICS_H

#include <stdint.h>
#include <stdbool.h>

#define TOP500_MAX_NAME_LEN   128
#define TOP500_MAX_MODEL_LEN   64
#define TOP500_MAX_INTERCONN   32
#define TOP500_HPL_PRECISION   64
#define TOP500_DEFAULT_EFF      0.65

typedef enum {
    BENCH_HPL,
    BENCH_HPCG,
    BENCH_IO500,
    BENCH_GREEN500,
    BENCH_MIXED
} benchmark_type_t;

typedef enum {
    ARCH_CPU_ONLY,
    ARCH_CPU_GPU,
    ARCH_CPU_FPGA,
    ARCH_ARM_BASED,
    ARCH_RISC_V,
    ARCH_VECTOR_ENGINE,
    ARCH_MANY_CORE
} node_arch_t;

typedef struct {
    uint64_t n;
    uint64_t nb;
    uint32_t p;
    uint32_t q;
    double   alpha;
    double   residual_threshold;
    uint32_t max_iterations;
    bool     use_lookahead;
    bool     use_recursive_panel;
} hpl_params_t;

typedef struct {
    node_arch_t arch;
    uint64_t    sockets;
    uint64_t    cores_per_socket;
    double      ghz_per_core;
    double      flops_per_cycle;
    double      simd_width;
    uint64_t    gpu_count;
    char        gpu_model[TOP500_MAX_MODEL_LEN];
    double      gpu_tflops_fp64;
    uint64_t    memory_gb;
    double      memory_bw_gbs;
    uint64_t    network_ports;
    double      network_speed_gbps;
    double      power_consumption_w;
} compute_node_spec_t;

typedef struct {
    uint32_t rank;
    char     system_name[TOP500_MAX_NAME_LEN];
    char     site[TOP500_MAX_NAME_LEN];
    uint32_t year;
    uint64_t total_cores;
    uint64_t num_accelerators;
    double   total_memory_tb;
    char     processor_model[TOP500_MAX_MODEL_LEN];
    char     interconnect_type[TOP500_MAX_INTERCONN];
    double   rmax_tflops;
    double   rpeak_tflops;
    double   efficiency;
    double   power_kw;
    double   green500_gflops_per_watt;
    double   hpcg_tflops;
    double   hpcg_ratio;
    double   io500_score;
    double   io500_bw_gibs;
    double   io500_iops_k;
} top500_entry_t;

typedef struct {
    double   total_power_mw;
    double   gflops_per_watt;
    double   pue;
    double   cooling_overhead_kw;
    double   renewable_percent;
    double   carbon_g_per_kwh;
} green500_metrics_t;

typedef struct {
    double   achieved_gflops;
    double   peak_ratio;
    double   memory_bw_gbs;
    double   flops_per_byte;
    uint64_t problem_size;
    uint32_t num_levels;
    double   symmetric_gauss_seidel_time;
    double   sparse_matrix_vector_time;
} hpcg_metrics_t;

typedef struct {
    double   total_score;
    double   mdtest_easy_create;
    double   mdtest_easy_stat;
    double   mdtest_hard_create;
    double   mdtest_hard_stat;
    double   ior_easy_write_gibs;
    double   ior_easy_read_gibs;
    double   ior_hard_write_gibs;
    double   ior_hard_read_gibs;
    double   find_score;
    uint64_t num_clients;
    uint64_t num_servers;
} io500_metrics_t;

typedef struct {
    double   matrix_size;
    double   total_gflops;
    double   elapsed_seconds;
    double   achieved_tflops;
    double   residual_norm;
    bool     passed;
    double   memory_used_gb;
    double   communication_pct;
} hpl_result_t;

double  compute_theoretical_peak(const compute_node_spec_t *node, uint64_t node_count);
double  simulate_hpl_rmax(const compute_node_spec_t *node, uint64_t node_count, double scale_factor);
double  compute_efficiency(double rmax, double rpeak);
void    compute_green500(const top500_entry_t *entry, green500_metrics_t *green);
double  simulate_hpcg_performance(const compute_node_spec_t *node, uint64_t node_count);
void    simulate_io500(io500_metrics_t *io500, uint64_t num_nodes, double storage_bw_gbs);
void    run_full_hpl_simulation(const compute_node_spec_t *node, uint64_t node_count,
                                const hpl_params_t *params, hpl_result_t *result);
void    print_top500_report(const top500_entry_t *entry);
void    print_hpl_diagnostics(const hpl_result_t *result);
void    init_default_hpl_params(hpl_params_t *params, uint64_t matrix_size);

#endif
