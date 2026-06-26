#include "monte_carlo_mc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define MT_N 624
#define MT_M 397
#define MT_MATRIX_A 0x9908b0dfUL
#define MT_UPPER_MASK 0x80000000UL
#define MT_LOWER_MASK 0x7fffffffUL

static unsigned long mt[MT_N];
static int mti = MT_N + 1;

unsigned int rng_lcg(unsigned int* seed) {
    *seed = *seed * 1103515245U + 12345U;
    return *seed;
}

double rng_lcg_uniform(unsigned int* seed) {
    return (double)(rng_lcg(seed) & 0x7FFFFFFF) / 0x7FFFFFFF;
}

void rng_mt_init(unsigned int seed) {
    mt[0] = seed & 0xffffffffUL;
    for (mti = 1; mti < MT_N; mti++) {
        mt[mti] = (1812433253UL * (mt[mti-1] ^ (mt[mti-1] >> 30)) + mti);
        mt[mti] &= 0xffffffffUL;
    }
}

double rng_mt_uniform(void) {
    unsigned long y;
    static unsigned long mag01[2] = {0x0UL, MT_MATRIX_A};
    if (mti >= MT_N) {
        int i;
        for (i = 0; i < MT_N - MT_M; i++) {
            y = (mt[i] & MT_UPPER_MASK) | (mt[i+1] & MT_LOWER_MASK);
            mt[i] = mt[i+MT_M] ^ (y >> 1) ^ mag01[y & 0x1UL];
        }
        for (; i < MT_N - 1; i++) {
            y = (mt[i] & MT_UPPER_MASK) | (mt[i+1] & MT_LOWER_MASK);
            mt[i] = mt[i+(MT_M-MT_N)] ^ (y >> 1) ^ mag01[y & 0x1UL];
        }
        y = (mt[MT_N-1] & MT_UPPER_MASK) | (mt[0] & MT_LOWER_MASK);
        mt[MT_N-1] = mt[MT_M-1] ^ (y >> 1) ^ mag01[y & 0x1UL];
        mti = 0;
    }
    y = mt[mti++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680UL;
    y ^= (y << 15) & 0xefc60000UL;
    y ^= (y >> 18);
    return y * (1.0/4294967296.0);
}

double qmc_sobol(unsigned long long i, unsigned int dim) {
    (void)dim;
    unsigned long long x = i;
    unsigned long long v = 1ULL << 63;
    double r = 0.0;
    while (v) {
        if (x & 1) {
            unsigned long long g = 0;
            for (int j = 0; j < 32; j++) {
                if (v & (1ULL << (63 - j))) {
                    g ^= (unsigned long long)((0x80000001ULL >> j) & 0xFFFFFFFFULL);
                }
            }
            r += (double)g / (double)(1ULL << 32);
        }
        x >>= 1;
        v >>= 1;
    }
    return r;
}

void qmc_latin_hypercube(double* samples, int n, int dim, unsigned int* seed) {
    for (int d = 0; d < dim; d++) {
        for (int i = 0; i < n; i++) {
            samples[d*n + i] = (double)(i + rng_lcg_uniform(seed)) / n;
        }
        for (int i = 0; i < n; i++) {
            int j = (int)(rng_lcg_uniform(seed) * n);
            double tmp = samples[d*n + i];
            samples[d*n + i] = samples[d*n + j];
            samples[d*n + j] = tmp;
        }
    }
}

void qmc_latin_hypercube_1d(double* samples, int n, unsigned int* seed) {
    qmc_latin_hypercube(samples, n, 1, seed);
}

void qmc_latin_hypercube_2d(double* x, double* y, int n, unsigned int* seed) {
    double* samples = (double*)malloc(2*n*sizeof(double));
    qmc_latin_hypercube(samples, n, 2, seed);
    for (int i = 0; i < n; i++) { x[i] = samples[i]; y[i] = samples[n+i]; }
    free(samples);
}

double mc_integrate_1d(double (*f)(double), double a, double b,
                       int n, unsigned int* seed) {
    double sum = 0, sum2 = 0;
    double vol = (b - a);
    for (int i = 0; i < n; i++) {
        double x = a + rng_lcg_uniform(seed) * (b - a);
        double fx = f(x);
        sum += fx;
        sum2 += fx*fx;
    }
    return vol * sum / n;
}

double mc_integrate_nd(double (*f)(const double*), int dim,
                       const double* a, const double* b,
                       int n, unsigned int* seed) {
    double sum = 0;
    double vol = 1.0;
    double* x = (double*)malloc(dim * sizeof(double));
    for (int d = 0; d < dim; d++) vol *= (b[d] - a[d]);
    for (int i = 0; i < n; i++) {
        for (int d = 0; d < dim; d++) x[d] = a[d] + rng_lcg_uniform(seed) * (b[d] - a[d]);
        sum += f(x);
    }
    free(x);
    return vol * sum / n;
}

double mc_metropolis_hastings(
    double (*target_pdf)(double),
    double (*proposal)(double, double),
    double x0, int burn_in, int n_samples,
    double* samples, unsigned int* seed) {
    double x = x0;
    int accepted = 0;
    for (int i = 0; i < burn_in + n_samples; i++) {
        double x_prop = proposal(x, rng_lcg_uniform(seed));
        double p_cur = target_pdf(x);
        double p_prop = target_pdf(x_prop);
        double alpha = (p_cur > 1e-300) ? p_prop / p_cur : 1.0;
        if (alpha > 1.0) alpha = 1.0;
        if (rng_lcg_uniform(seed) < alpha) {
            x = x_prop;
            if (i >= burn_in) accepted++;
        }
        if (i >= burn_in) samples[i - burn_in] = x;
    }
    return (double)accepted / n_samples;
}

void mc_metropolis_hastings_nd(
    double (*target_pdf)(const double*),
    void (*proposal)(const double* current, double* proposed),
    int dim, const double* x0, int burn_in, int n_samples,
    double** samples, unsigned int* seed) {
    double* x_cur = (double*)malloc(dim * sizeof(double));
    double* x_prop = (double*)malloc(dim * sizeof(double));
    memcpy(x_cur, x0, dim * sizeof(double));
    for (int i = 0; i < burn_in + n_samples; i++) {
        proposal(x_cur, x_prop);
        double p_cur = target_pdf(x_cur);
        double p_prop = target_pdf(x_prop);
        double alpha = (p_cur > 1e-300) ? p_prop / p_cur : 1.0;
        if (alpha > 1.0) alpha = 1.0;
        if (rng_lcg_uniform(seed) < alpha) memcpy(x_cur, x_prop, dim * sizeof(double));
        if (i >= burn_in && samples) {
            for (int d = 0; d < dim; d++) samples[i - burn_in][d] = x_cur[d];
        }
    }
    free(x_cur); free(x_prop);
}

double mc_importance_sample_1d(double (*f)(double),
                               double (*g_pdf)(double),
                               double (*g_inv_cdf)(double),
                               int n, unsigned int* seed) {
    double sum = 0;
    for (int i = 0; i < n; i++) {
        double u = rng_lcg_uniform(seed);
        double x = g_inv_cdf(u);
        double g_val = g_pdf(x);
        if (g_val > 1e-300) sum += f(x) / g_val;
    }
    return sum / n;
}

double mc_stratified_1d(double (*f)(double), double a, double b,
                        int n_strata, int n_per_stratum,
                        unsigned int* seed) {
    double dx = (b - a) / n_strata;
    double total = 0;
    for (int s = 0; s < n_strata; s++) {
        double sum = 0;
        double a_s = a + s * dx;
        for (int i = 0; i < n_per_stratum; i++) {
            double x = a_s + rng_lcg_uniform(seed) * dx;
            sum += f(x);
        }
        total += dx * sum / n_per_stratum;
    }
    return total;
}

double mc_error_estimate(const double* samples, int n, double* mean_out) {
    double mean = 0;
    for (int i = 0; i < n; i++) mean += samples[i];
    mean /= n;
    if (mean_out) *mean_out = mean;
    double var = 0;
    for (int i = 0; i < n; i++) { double d = samples[i] - mean; var += d*d; }
    var /= (n - 1 > 0) ? (n - 1) : 1;
    return sqrt(var / n);
}
