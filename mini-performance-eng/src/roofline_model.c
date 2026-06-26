#include "roofline_model.h"
#include <stdio.h>
#include <math.h>
#include <string.h>

static const roofline_arch_spec_t arch_specs[ROOFLINE_ARCH_COUNT] = {
    [ROOFLINE_ARCH_CPU_GENERIC]  = { 200.0,  50.0, 0, 0.0 },
    [ROOFLINE_ARCH_CPU_HASWELL]  = { 500.0,  60.0, 0, 0.0 },
    [ROOFLINE_ARCH_CPU_SKYLAKE]  = { 1000.0, 80.0, 0, 0.0 },
    [ROOFLINE_ARCH_CPU_ZEN3]     = { 800.0,  50.0, 0, 0.0 },
    [ROOFLINE_ARCH_CPU_ZEN4]     = { 1500.0, 70.0, 0, 0.0 },
    [ROOFLINE_ARCH_GPU_A100]     = { 19500.0, 1555.0, 1, 2039.0 },
    [ROOFLINE_ARCH_GPU_H100]     = { 34000.0, 2039.0, 1, 3350.0 },
};

void roofline_init(roofline_model_t *model, roofline_arch_t arch)
{
    memset(model, 0, sizeof(*model));
    model->arch = arch;
    if (arch >= 0 && arch < ROOFLINE_ARCH_COUNT) {
        model->spec = arch_specs[arch];
    }
    model->num_cache_levels = 0;
}

void roofline_add_cache_level(roofline_model_t *model,
                              double bandwidth_gbs, const char *name)
{
    if (model->num_cache_levels >= ROOFLINE_MAX_LEVELS) return;
    int idx = model->num_cache_levels++;
    model->cache_levels[idx].peak_bandwidth_gbs = bandwidth_gbs;
    model->cache_levels[idx].level_name = name;
}

double roofline_ridge_point(const roofline_model_t *model)
{
    if (model->spec.peak_bandwidth_gbs <= 0.0) return 0.0;
    return model->spec.peak_gflops / model->spec.peak_bandwidth_gbs;
}

roofline_bound_t roofline_classify(const roofline_model_t *model,
                                   double ai, double attained_gflops)
{
    (void)attained_gflops;
    double ridge = roofline_ridge_point(model);
    double mem_limit = model->spec.peak_bandwidth_gbs * ai;
    double comp_limit = model->spec.peak_gflops;
    double attainable = mem_limit < comp_limit ? mem_limit : comp_limit;

    if (attained_gflops <= 0.0) {
        return (ai >= ridge) ? ROOFLINE_BOUND_COMPUTE : ROOFLINE_BOUND_MEMORY;
    }
    double mem_dist = fabs(attained_gflops - mem_limit);
    double comp_dist = fabs(attained_gflops - comp_limit);
    return (mem_dist < comp_dist) ? ROOFLINE_BOUND_MEMORY : ROOFLINE_BOUND_COMPUTE;
}

double roofline_attainable_gflops(const roofline_model_t *model, double ai)
{
    double mem_limit = model->spec.peak_bandwidth_gbs * ai;
    double comp_limit = model->spec.peak_gflops;
    return mem_limit < comp_limit ? mem_limit : comp_limit;
}

double roofline_cache_attainable(const roofline_model_t *model,
                                 int cache_level, double ai)
{
    if (cache_level < 0 || cache_level >= model->num_cache_levels) {
        return roofline_attainable_gflops(model, ai);
    }
    double mem_limit = model->cache_levels[cache_level].peak_bandwidth_gbs * ai;
    double comp_limit = model->spec.peak_gflops;
    return mem_limit < comp_limit ? mem_limit : comp_limit;
}

void roofline_analyze_kernel(roofline_kernel_t *kernel,
                             const roofline_model_t *model,
                             double ai, double attained_gflops)
{
    kernel->arithmetic_intensity = ai;
    kernel->attainable_gflops = attained_gflops;
    kernel->ridge_point = roofline_ridge_point(model);
    kernel->bound = roofline_classify(model, ai, attained_gflops);
}

const char *roofline_bound_string(roofline_bound_t bound)
{
    switch (bound) {
    case ROOFLINE_BOUND_MEMORY:  return "Memory Bound";
    case ROOFLINE_BOUND_COMPUTE: return "Compute Bound";
    default:                     return "Unknown";
    }
}

const char *roofline_opt_strategy(roofline_bound_t bound)
{
    switch (bound) {
    case ROOFLINE_BOUND_MEMORY:
        return "Improve data locality, cache reuse, reduce memory traffic, "
               "use blocking/tiling, compress data structures";
    case ROOFLINE_BOUND_COMPUTE:
        return "Increase ILP, unroll loops, use SIMD/vectorization, "
               "improve instruction mix, reduce instruction overhead";
    default:
        return "Profile further to determine bottleneck";
    }
}

void roofline_print_model(const roofline_model_t *model)
{
    const char *arch_names[] = {
        "CPU Generic", "Haswell", "Skylake", "Zen3", "Zen4",
        "GPU A100", "GPU H100"
    };
    printf("=== Roofline Model: %s ===\n",
           arch_names[model->arch < ROOFLINE_ARCH_COUNT ? model->arch : 0]);
    printf("Peak GFLOPS:         %.1f\n", model->spec.peak_gflops);
    printf("Peak Memory BW:      %.1f GB/s\n", model->spec.peak_bandwidth_gbs);
    printf("Ridge Point (AI):    %.2f FLOP/byte\n", roofline_ridge_point(model));
    if (model->spec.has_hbm) {
        printf("HBM Bandwidth:       %.1f GB/s\n", model->spec.hbm_bandwidth_gbs);
    }
    for (int i = 0; i < model->num_cache_levels; i++) {
        printf("Cache %s BW:      %.1f GB/s\n",
               model->cache_levels[i].level_name,
               model->cache_levels[i].peak_bandwidth_gbs);
    }
}

void roofline_print_kernel(const roofline_kernel_t *kernel)
{
    printf("=== Kernel Analysis ===\n");
    printf("Arithmetic Intensity: %.4f FLOP/byte\n", kernel->arithmetic_intensity);
    printf("Attainable GFLOPS:    %.1f\n", kernel->attainable_gflops);
    printf("Ridge Point (AI):     %.2f FLOP/byte\n", kernel->ridge_point);
    printf("Classification:       %s\n", roofline_bound_string(kernel->bound));
    printf("Strategy:             %s\n", roofline_opt_strategy(kernel->bound));
}

double roofline_efficiency(const roofline_model_t *model,
                           double ai, double attained_gflops)
{
    double ceiling = roofline_attainable_gflops(model, ai);
    if (ceiling <= 0.0) return 0.0;
    return (attained_gflops / ceiling) * 100.0;
}
