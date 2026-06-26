#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "monte_carlo_mc.h"

static double f_square(double x) { return x*x; }
static double f_gauss_2d(const double* x) { return exp(-0.5*(x[0]*x[0] + x[1]*x[1])); }

static double target_normal(double x) {
    return exp(-0.5 * x * x);
}

static double proposal_rw(double x, double u) {
    return x + 0.5 * (u - 0.5);
}

static double g_pdf_uniform(double x) { (void)x; return 1.0; }
static double g_inv_cdf_uniform(double u) { return u; }

int main(void) {
    printf("=== Monte Carlo Examples ===\n\n");

    unsigned int seed = 12345;

    printf("1. LCG uniform random numbers:\n");
    for (int i = 0; i < 5; i++) printf("   %f\n", rng_lcg_uniform(&seed));
    printf("\n");

    printf("2. Mersenne Twister:\n");
    rng_mt_init(42);
    for (int i = 0; i < 5; i++) printf("   %f\n", rng_mt_uniform());
    printf("\n");

    printf("3. MC integration: int_0^1 x^2 dx = 1/3\n");
    double result = mc_integrate_1d(f_square, 0, 1, 10000, &seed);
    printf("   Result = %f (exact = %f)\n\n", result, 1.0/3.0);

    printf("4. 2D MC integration: int exp(-0.5*(x^2+y^2)) dxdy\n");
    double a[] = {-1, -1}, b[] = {1, 1};
    result = mc_integrate_nd(f_gauss_2d, 2, a, b, 10000, &seed);
    printf("   Result = %f\n\n", result);

    printf("5. MCMC Metropolis-Hastings: N(0,1) target\n");
    int n_samples = 5000;
    double* samples = (double*)malloc(n_samples * sizeof(double));
    double ar = mc_metropolis_hastings(target_normal, proposal_rw, 0.0,
                                        1000, n_samples, samples, &seed);
    double mean;
    double se = mc_error_estimate(samples, n_samples, &mean);
    printf("   Mean = %f, SE = %f, Accept rate = %.2f\n\n", mean, se, ar);
    free(samples);

    printf("6. Importance sampling\n");
    result = mc_importance_sample_1d(f_square, g_pdf_uniform, g_inv_cdf_uniform,
                                      10000, &seed);
    printf("   Result = %f (exact = %f)\n\n", result, 1.0/3.0);

    printf("7. Stratified sampling\n");
    result = mc_stratified_1d(f_square, 0, 1, 10, 1000, &seed);
    printf("   Result = %f (exact = %f)\n\n", result, 1.0/3.0);

    printf("8. Latin Hypercube samples:\n");
    double lh_samples[20];
    qmc_latin_hypercube_1d(lh_samples, 10, &seed);
    printf("   ");
    for (int i = 0; i < 10; i++) printf("%.3f ", lh_samples[i]);
    printf("\n");

    return 0;
}
