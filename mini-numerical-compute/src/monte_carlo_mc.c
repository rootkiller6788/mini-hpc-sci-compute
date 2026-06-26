#include "monte_carlo_mc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

/* =========================================================================
 *  L5: Gibbs Sampling (component-wise MCMC)
 *
 *  For multivariate target pi(x_1,...,x_d), sample each component
 *  from its full conditional pi(x_i | x_{-i}).  No rejection needed
 *  (acceptance rate = 1).
 *
 *  Algorithm (Geman & Geman, 1984):
 *    For k=1..d: x_k^{(t+1)} ~ pi(x_k | x_1^{(t+1)},...,x_{k-1}^{(t+1)},
 *                                            x_{k+1}^{(t)},...,x_d^{(t)})
 *
 *  Converges to target under positivity (Hammersley-Clifford theorem).
 *  Used extensively in Bayesian inference (BUGS, JAGS, Stan).
 * ========================================================================= */

void mc_gibbs_sampler(
    void (*sample_conditional)(int comp, const double* x, double* xnew,
                                unsigned int* seed),
    int dim, double* x, int burn_in, int n_samples,
    double** samples, unsigned int* seed) {
    for (int iter = 0; iter < burn_in + n_samples; iter++) {
        for (int d = 0; d < dim; d++) {
            double xnew;
            sample_conditional(d, x, &xnew, seed);
            x[d] = xnew;
        }
        if (iter >= burn_in && samples) {
            for (int d = 0; d < dim; d++)
                samples[iter - burn_in][d] = x[d];
        }
    }
}

/* =========================================================================
 *  L8: Antithetic Variates (variance reduction)
 *
 *  For estimator I^ = (1/n) sum f(U_i): use pairs (U_i, 1-U_i).
 *  If f is monotone, Cov(f(U), f(1-U)) < 0, so variance is reduced.
 *
 *  I^_antithetic = (1/n) sum_{i=1}^{n/2} [ f(U_i) + f(1-U_i) ]
 *
 *  Theorem: Var(I^_ant) = (1/2n)[Var(f(U)) + Cov(f(U),f(1-U))].
 *  If Cov < 0, variance is reduced by up to 50%.
 * ========================================================================= */

double mc_antithetic_1d(double (*f)(double), double a, double b,
                         int n_pairs, unsigned int* seed) {
    double vol = (b - a);
    double sum = 0.0;
    for (int i = 0; i < n_pairs; i++) {
        double u = rng_lcg_uniform(seed);
        double x1 = a + u * vol;
        double x2 = a + (1.0 - u) * vol;
        sum += f(x1) + f(x2);
    }
    return vol * sum / (2.0 * n_pairs);
}

/* =========================================================================
 *  L8: Control Variates (variance reduction, Rubinstein 1981)
 *
 *  I^_cv = (1/n) sum [f(U_i) - c*(g(U_i) - mu_g)]
 *  where E[g(U)] = mu_g is known analytically.
 *
 *  Optimal c* = Cov(f,g)/Var(g).  Variance reduction factor:
 *    Var(I^_cv) / Var(I^_mc) = 1 - Corr(f,g)^2
 *
 *  Good control g: easy integral, highly correlated with f.
 * ========================================================================= */

double mc_control_variate_1d(double (*f)(double),
                              double (*g)(double), double mu_g,
                              double a, double b, int n, unsigned int* seed) {
    double vol = (b - a);
    double* f_vals = (double*)malloc(n * sizeof(double));
    double* g_vals = (double*)malloc(n * sizeof(double));
    double sum_f = 0.0, sum_g = 0.0, sum_fg = 0.0, sum_gg = 0.0;

    for (int i = 0; i < n; i++) {
        double x = a + rng_lcg_uniform(seed) * vol;
        f_vals[i] = f(x);
        g_vals[i] = g(x);
        sum_f += f_vals[i];
        sum_g += g_vals[i];
    }
    double mean_f = sum_f / n;
    double mean_g = sum_g / n;

    for (int i = 0; i < n; i++) {
        double df = f_vals[i] - mean_f;
        double dg = g_vals[i] - mean_g;
        sum_fg += df * dg;
        sum_gg += dg * dg;
    }
    double cov_fg = sum_fg / (n - 1);
    double var_g  = sum_gg / (n - 1);
    double c_star = (var_g > 1e-16) ? cov_fg / var_g : 0.0;

    free(f_vals); free(g_vals);
    return vol * (mean_f - c_star * (mean_g - mu_g));
}

/* =========================================================================
 *  L8: Randomized Quasi-Monte Carlo (RQMC)
 *
 *  Randomly shift (Cranley-Patterson rotation) low-discrepancy
 *  sequences to get unbiased estimates with convergence O(n^{-1+eps})
 *  vs O(n^{-1/2}) for plain MC.
 *
 *  I^_RQMC = (1/m) sum_{i=1}^m (1/n) sum_{j=1}^n f(a + (b-a)*((s_j + delta_i) mod 1))
 *  where s_j are Sobol points and delta_i ~ U[0,1]^d.
 *
 *  Theorem (Owen, 1997): Randomized Sobol nets have RMSE O(n^{-3/2} log^{d-1} n).
 * ========================================================================= */

double mc_randomized_qmc_1d(double (*f)(double), double a, double b,
                             int n, int m_shifts, unsigned int* seed) {
    double vol = (b - a);
    double total = 0.0;

    for (int shift = 0; shift < m_shifts; shift++) {
        double delta = rng_lcg_uniform(seed);  /* Cranley-Patterson shift */
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            double sobol_pt = qmc_sobol((unsigned long long)i, 0);
            double x = a + fmod(sobol_pt + delta, 1.0) * vol;
            sum += f(x);
        }
        total += sum / n;
    }
    return vol * total / m_shifts;
}

/* =========================================================================
 *  L7: Monte Carlo Option Pricing (Black-Scholes)
 *
 *  European call: C = e^{-rT} E[max(S_T - K, 0)]
 *  S_T = S_0 * exp((r - sigma^2/2)*T + sigma*sqrt(T)*Z),  Z ~ N(0,1)
 *
 *  Box-Muller transform: Z = sqrt(-2*ln U_1) * cos(2*pi*U_2)
 *  for U_1, U_2 ~ U[0,1] independent.
 *
 *  Application of MC to quantitative finance (L7).
 * ========================================================================= */

double mc_european_call_price(double S0, double K, double r, double sigma,
                               double T, int n_paths, unsigned int* seed) {
    double sum = 0.0;
    double drift = (r - 0.5*sigma*sigma) * T;
    double vol   = sigma * sqrt(T);

    for (int i = 0; i < n_paths; i++) {
        /* Box-Muller */
        double u1 = rng_lcg_uniform(seed);
        double u2 = rng_lcg_uniform(seed);
        double z = sqrt(-2.0 * log(u1 + 1e-16)) * cos(2.0 * M_PI * u2);
        double ST = S0 * exp(drift + vol * z);
        double payoff = (ST > K) ? (ST - K) : 0.0;
        sum += payoff;
    }
    return exp(-r * T) * sum / n_paths;
}
