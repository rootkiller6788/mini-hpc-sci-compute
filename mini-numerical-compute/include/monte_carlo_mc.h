#ifndef MONTE_CARLO_MC_H
#define MONTE_CARLO_MC_H

/* --- Random Number Generators --- */
unsigned int rng_lcg(unsigned int* seed);
double       rng_lcg_uniform(unsigned int* seed);

void   rng_mt_init(unsigned int seed);
double rng_mt_uniform(void);

/* --- Quasi-Monte Carlo --- */
double qmc_sobol(unsigned long long i, unsigned int dim);

void   qmc_latin_hypercube(double* samples, int n, int dim, unsigned int* seed);
void   qmc_latin_hypercube_1d(double* samples, int n, unsigned int* seed);
void   qmc_latin_hypercube_2d(double* x, double* y, int n, unsigned int* seed);

/* --- Monte Carlo Integration --- */
double mc_integrate_1d(double (*f)(double), double a, double b,
                       int n, unsigned int* seed);

double mc_integrate_nd(double (*f)(const double*), int dim,
                       const double* a, const double* b,
                       int n, unsigned int* seed);

/* --- MCMC: Metropolis-Hastings --- */
double mc_metropolis_hastings(
    double (*target_pdf)(double),
    double (*proposal)(double, double),
    double x0, int burn_in, int n_samples,
    double* samples, unsigned int* seed);

void mc_metropolis_hastings_nd(
    double (*target_pdf)(const double*),
    void (*proposal)(const double* current, double* proposed),
    int dim, const double* x0, int burn_in, int n_samples,
    double** samples, unsigned int* seed);

/* --- Importance Sampling --- */
double mc_importance_sample_1d(double (*f)(double),
                               double (*g_pdf)(double),
                               double (*g_inv_cdf)(double),
                               int n, unsigned int* seed);

/* --- Stratified Sampling --- */
double mc_stratified_1d(double (*f)(double), double a, double b,
                        int n_strata, int n_per_stratum,
                        unsigned int* seed);

/* --- Error Estimation --- */
double mc_error_estimate(const double* samples, int n, double* mean_out);

/* L5: Gibbs sampling (component-wise MCMC, Geman & Geman 1984) */
void mc_gibbs_sampler(void (*sample_conditional)(int comp, const double* x,
                       double* xnew, unsigned int* seed),
                       int dim, double* x, int burn_in, int n_samples,
                       double** samples, unsigned int* seed);

/* L8: Antithetic variates (variance reduction) */
double mc_antithetic_1d(double (*f)(double), double a, double b,
                         int n_pairs, unsigned int* seed);

/* L8: Control variates (variance reduction, Rubinstein 1981) */
double mc_control_variate_1d(double (*f)(double),
                              double (*g)(double), double mu_g,
                              double a, double b, int n, unsigned int* seed);

/* L8: Randomized QMC (Cranley-Patterson rotation) */
double mc_randomized_qmc_1d(double (*f)(double), double a, double b,
                             int n, int m_shifts, unsigned int* seed);

/* L7: European call option pricing (Black-Scholes MC) */
double mc_european_call_price(double S0, double K, double r, double sigma,
                               double T, int n_paths, unsigned int* seed);

#endif
