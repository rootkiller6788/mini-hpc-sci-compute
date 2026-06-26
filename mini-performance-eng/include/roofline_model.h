#ifndef ROOFLINE_MODEL_H
#define ROOFLINE_MODEL_H

#include <stddef.h>
#include <stdint.h>

#define ROOFLINE_MAX_LEVELS 6

typedef enum {
    ROOFLINE_BOUND_UNKNOWN,
    ROOFLINE_BOUND_MEMORY,
    ROOFLINE_BOUND_COMPUTE
} roofline_bound_t;

typedef enum {
    ROOFLINE_ARCH_CPU_GENERIC,
    ROOFLINE_ARCH_CPU_HASWELL,
    ROOFLINE_ARCH_CPU_SKYLAKE,
    ROOFLINE_ARCH_CPU_ZEN3,
    ROOFLINE_ARCH_CPU_ZEN4,
    ROOFLINE_ARCH_GPU_A100,
    ROOFLINE_ARCH_GPU_H100,
    ROOFLINE_ARCH_COUNT
} roofline_arch_t;

typedef struct {
    double peak_gflops;
    double peak_bandwidth_gbs;
    int has_hbm;
    double hbm_bandwidth_gbs;
} roofline_arch_spec_t;

typedef struct {
    double peak_bandwidth_gbs;
    const char *level_name;
} roofline_cache_level_t;

typedef struct {
    roofline_arch_t arch;
    roofline_arch_spec_t spec;
    roofline_cache_level_t cache_levels[ROOFLINE_MAX_LEVELS];
    int num_cache_levels;
} roofline_model_t;

typedef struct {
    double arithmetic_intensity;
    double attainable_gflops;
    double ridge_point;
    roofline_bound_t bound;
} roofline_kernel_t;

void roofline_init(roofline_model_t *model, roofline_arch_t arch);

void roofline_add_cache_level(roofline_model_t *model,
                              double bandwidth_gbs, const char *name);

double roofline_ridge_point(const roofline_model_t *model);

roofline_bound_t roofline_classify(const roofline_model_t *model,
                                   double ai, double attained_gflops);

double roofline_attainable_gflops(const roofline_model_t *model, double ai);

double roofline_cache_attainable(const roofline_model_t *model,
                                 int cache_level, double ai);

void roofline_analyze_kernel(roofline_kernel_t *kernel,
                             const roofline_model_t *model,
                             double ai, double attained_gflops);

const char *roofline_bound_string(roofline_bound_t bound);

const char *roofline_opt_strategy(roofline_bound_t bound);

void roofline_print_model(const roofline_model_t *model);

void roofline_print_kernel(const roofline_kernel_t *kernel);

double roofline_efficiency(const roofline_model_t *model,
                           double ai, double attained_gflops);

#endif
