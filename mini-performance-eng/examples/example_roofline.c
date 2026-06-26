#include "roofline_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(void)
{
    roofline_model_t model;
    roofline_init(&model, ROOFLINE_ARCH_GPU_A100);

    roofline_add_cache_level(&model, 19000.0, "L1");
    roofline_add_cache_level(&model, 4000.0,  "L2");

    roofline_print_model(&model);
    printf("\n");

    double ai_values[] = { 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0 };
    int nai = sizeof(ai_values) / sizeof(ai_values[0]);

    printf("=== Roofline Analysis ===\n");
    printf("%-12s %-16s %-16s %-16s %s\n",
           "AI (FLOP/B)", "Attainable GFLOPS", "Efficiency(%)",
           "Bound", "Strategy Summary");

    for (int i = 0; i < nai; i++) {
        double ai = ai_values[i];
        double ceiling = roofline_attainable_gflops(&model, ai);
        double ridge = roofline_ridge_point(&model);
        roofline_bound_t bound = (ai >= ridge) ? ROOFLINE_BOUND_COMPUTE
                                               : ROOFLINE_BOUND_MEMORY;
        double attained = ceiling * 0.75;
        double eff = roofline_efficiency(&model, ai, attained);

        printf("%-12.2f %-16.1f %-16.1f %-16s ",
               ai, attained, eff, roofline_bound_string(bound));

        if (bound == ROOFLINE_BOUND_MEMORY)
            printf("Block/tile, fuse loops, increase reuse\n");
        else
            printf("SIMD, unroll, ILP optimization\n");
    }

    printf("\n=== Kernel Analysis ===\n");
    {
        roofline_kernel_t kernel;
        roofline_analyze_kernel(&kernel, &model, 1.5, 1200.0);
        roofline_print_kernel(&kernel);
        printf("Efficiency: %.1f%%\n",
               roofline_efficiency(&model, kernel.arithmetic_intensity,
                                   kernel.attainable_gflops));
    }
    printf("\n");
    {
        roofline_kernel_t kernel;
        roofline_analyze_kernel(&kernel, &model, 50.0, 15000.0);
        roofline_print_kernel(&kernel);
        printf("Efficiency: %.1f%%\n",
               roofline_efficiency(&model, kernel.arithmetic_intensity,
                                   kernel.attainable_gflops));
    }

    return 0;
}
