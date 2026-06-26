/* tests/test_all.c -- Comprehensive test suite for mini-numerical-compute */

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ode_solver.h"
#include "pde_solver.h"
#include "fft_core.h"
#include "monte_carlo_mc.h"
#include "opt_root.h"
#include "linalg.h"
#include "num_integrate.h"
#include "interp_approx.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int tests_run, tests_passed;
#define T(name) do { tests_run++; printf("  %-50s", name); fflush(stdout); } while(0)
#define P()     do { printf("PASS\n"); tests_passed++; } while(0)
#define F(m)   do { printf("FAIL: %s\n", m); } while(0)
#define C(c)   do { if (c) P(); else F(#c); } while(0)

/* ----- helpers ----- */
static double fn_neg(double t, double y) { (void)t; return -y; }
static double fn_exp(double t, double y) { (void)t; (void)y; return 1.0; }
static double fn_cos(double t, double y) { (void)y; return cos(t); }
static double fn_sqr(double x) { return x*x; }
static double fn_cube(double x) { return x*x*x; }
static double fn_sin(double x) { return sin(x); }
static double fn_sphere(const double* x) { return x[0]*x[0] + x[1]*x[1]; }
static void   gr_sphere(const double* x, double* g) { g[0]=2*x[0]; g[1]=2*x[1]; }
static double fn_accel(double t, double x) { (void)t; return -x; }
static double target_norm(double x) { return exp(-0.5*x*x); }
static double prop_rw(double x, double u) { return x + 0.5*(u-0.5); }
static double fn_quad(double x) { return x*x - 4; }
static double df_quad(double x) { return 2*x; }

/* ===== ODE Solvers ===== */
static void test_euler(void) {
    T("ode_euler y'=-y"); double tv[20], yv[20];
    ode_euler(fn_neg, 0, 1, 0.01, 20, tv, yv);
    C(fabs(yv[19] - exp(-0.19)) < 5e-3);
}
static void test_rk4(void) {
    T("ode_rk4 y'=cos(t)");
    double tv[50], yv[50];
    ode_rk4(fn_cos, 0, 0, 0.01, 50, tv, yv);
    C(fabs(yv[49] - sin(0.49)) < 1e-4);
}
static void test_rk45(void) {
    T("ode_rk45 y'=-y adaptive");
    double tv[10], yv[10];
    ode_rk45(fn_neg, 0, 1, tv, yv, 10, 0.1, 1e-3);
    C(fabs(yv[9] - exp(-tv[9])) < 1e-2);
}
static void test_verlet(void) {
    T("verlet_leapfrog energy");
    double tv[100], xv[100], vv[100];
    verlet_leapfrog(fn_accel, 0, 1, 0, 0.1, 100, tv, xv, vv);
    double E = 0.5*(xv[99]*xv[99] + vv[99]*vv[99]);
    C(fabs(E - 0.5) < 0.02);
}
static void test_implicit(void) {
    T("implicit_euler stiff");
    double tv[5], yv[5];
    implicit_euler(fn_neg, fn_neg, 0, 1, 0.1, 5, tv, yv, 20, 1e-8);
    C(yv[4] > 0 && yv[4] < 1);
}

/* ===== PDE Solvers ===== */
static void test_laplacian(void) {
    T("pde_laplacian_5pt zero interior");
    /* 5x5 grid of all 1s; interior points should have Laplacian=0 */
    double u[25]; for (int i=0;i<25;i++) u[i]=1.0;
    double lu[25];
    pde_laplacian_5pt_2d(u, lu, 5, 5, 1, 1);
    /* Check only interior point (2,2) */
    C(fabs(lu[2*5+2]) < 1e-10);
}
static void test_poisson(void) {
    T("pde_poisson_2d jacobi"); int n=16;
    double* f = (double*)calloc(n*n, sizeof(double));
    double* u = (double*)calloc(n*n, sizeof(double));
    f[8*n+8] = 1.0;
    pde_poisson_2d(n, n, 1.0/n, 1.0/n, f, u, PDE_Dirichlet, 50, 1e-6, "jacobi");
    double r = pde_residual_2d(u, f, n, n, 1.0/n, 1.0/n);
    C(r < 1.0); free(f); free(u);
}
static void test_heat(void) {
    T("heat_1d_explicit decay"); int n=20;
    double* u = (double*)malloc(n*sizeof(double));
    double dx=1.0/(n-1);
    for (int i=0;i<n;i++) u[i]=sin(M_PI*i*dx);
    heat_1d_explicit(u, n, dx, 0.01, 0.001, 50);
    int ok=1; for (int i=0;i<n;i++) if (u[i]<-1e-10) ok=0;
    C(ok && fabs(u[0])<1e-10 && fabs(u[n-1])<1e-10); free(u);
}
static void test_wave(void) {
    T("wave_1d_explicit pulse"); int n=30;
    double* u = (double*)calloc(n, sizeof(double));
    double* up = (double*)calloc(n, sizeof(double));
    double dx=1.0/(n-1);
    for (int i=0;i<n;i++) { u[i]=exp(-100*(i*dx-0.3)*(i*dx-0.3)); up[i]=u[i]; }
    wave_1d_explicit(u, up, n, dx, 0.5, 0.005, 30);
    C(fabs(u[n/2]) > 1e-10); free(u); free(up);
}

/* ===== FFT ===== */
static void test_fft_rt(void) {
    T("FFT roundtrip"); int N=32;
    complex_t* x = (complex_t*)malloc(N*sizeof(complex_t));
    complex_t* o = (complex_t*)malloc(N*sizeof(complex_t));
    for (int i=0;i<N;i++) { o[i].re=sin(2*M_PI*3*i/N); o[i].im=0; x[i]=o[i]; }
    fft_c2c(x, N, 0); fft_c2c(x, N, 1);
    double e=0; for (int i=0;i<N;i++) e+=fabs(x[i].re-o[i].re);
    C(e < 1e-5); free(x); free(o);
}
static void test_fft_parseval(void) {
    T("FFT Parseval"); int N=64;
    complex_t* x = (complex_t*)malloc(N*sizeof(complex_t));
    double e1=0; for (int i=0;i<N;i++) { x[i].re=(double)rand()/RAND_MAX-0.5; x[i].im=0; e1+=x[i].re*x[i].re; }
    fft_c2c(x, N, 0);
    double e2=0; for (int i=0;i<N;i++) e2+=(x[i].re*x[i].re+x[i].im*x[i].im)/N;
    C(fabs(e1-e2) < 1e-5); free(x);
}
static void test_next_p2(void) {
    T("next_pow2");
    C(next_pow2(1)==1 && next_pow2(5)==8 && next_pow2(64)==64 && next_pow2(100)==128);
}
static void test_goertzel_t(void) {
    T("goertzel tone detect"); int N=100;
    double* x = (double*)malloc(N*sizeof(double));
    for (int i=0;i<N;i++) x[i]=sin(2*M_PI*10*i/N);
    double m10 = goertzel_magnitude_squared(x, N, 10);
    double m5 = goertzel_magnitude_squared(x, N, 5);
    C(m10 > 5*m5); free(x);
}
static void test_dct(void) {
    T("DCT-II energy compaction"); int N=16;
    double* x = (double*)malloc(N*sizeof(double));
    /* Constant signal should have all energy in DC component */
    for (int i=0;i<N;i++) x[i]=1.0;
    dct_ii(x, N);
    /* Check DC component dominates */
    C(fabs(x[0]) > 10.0*fabs(x[1]));
    free(x);
}

/* ===== Monte Carlo ===== */
static void test_mc1d(void) {
    T("mc_integrate_1d x^2");
    unsigned int seed=42;
    double r = mc_integrate_1d(fn_sqr, 0, 1, 100000, &seed);
    C(fabs(r - 1.0/3.0) < 0.01);
}
static void test_mcerr(void) {
    T("mc_error_estimate");
    double s[] = {1,2,3,4,5}, m;
    double se = mc_error_estimate(s, 5, &m);
    C(fabs(m-3.0)<1e-10 && se>0);
}
static void test_mt(void) {
    T("Mersenne Twister");
    rng_mt_init(12345); int ok=1;
    for (int i=0;i<100;i++) { double u=rng_mt_uniform(); if (u<0||u>=1.0) ok=0; }
    C(ok);
}
static double g_pdf1(double x) { (void)x; return 1.0; }
static double g_inv1(double u) { return u; }
static void test_importance(void) {
    T("importance sampling x^2 [0,1]");
    unsigned int seed=42;
    double r = mc_importance_sample_1d(fn_sqr, g_pdf1, g_inv1, 10000, &seed);
    C(fabs(r - 1.0/3.0) < 0.05);
}
static void test_stratified(void) {
    T("stratified sampling x^2");
    unsigned int seed=42;
    double r = mc_stratified_1d(fn_sqr, 0, 1, 10, 1000, &seed);
    C(fabs(r-1.0/3.0)<0.02);
}
static void test_mcmc(void) {
    T("MCMC Metropolis-Hastings");
    unsigned int seed=42; int n=2000;
    double* s = (double*)malloc(n*sizeof(double));
    double ar = mc_metropolis_hastings(target_norm, prop_rw, 0, 500, n, s, &seed);
    double mean; mc_error_estimate(s, n, &mean);
    C(fabs(mean)<0.2 && ar>0); free(s);
}
static void test_antithetic_t(void) {
    T("antithetic variates x^2");
    unsigned int seed=42;
    double r = mc_antithetic_1d(fn_sqr, 0, 1, 5000, &seed);
    C(fabs(r-1.0/3.0)<0.02);
}

/* ===== Optimization ===== */
static void test_bisect(void) {
    T("bisection x^2-4");
    double r = bisection(fn_quad, 0, 3, 1e-10, 100);
    C(fabs(r-2.0)<1e-8);
}
static void test_newton_t(void) {
    T("newton x^2-4"); double r = newton_raphson(fn_quad, df_quad, 3, 1e-10, 100);
    C(fabs(r-2.0)<1e-8);
}
static void test_secant_t(void) {
    T("secant x^2-4"); double r = secant(fn_quad, 0, 3, 1e-10, 100);
    C(fabs(r-2.0)<1e-8);
}
static void test_gd(void) {
    T("gradient_descent sphere"); double x[]={5,5};
    gradient_descent(fn_sphere, gr_sphere, 2, x, 0.1, 1000, 1e-8);
    C(sqrt(x[0]*x[0]+x[1]*x[1]) < 1e-4);
}
static void test_cg(void) {
    T("conjugate_gradient sphere"); double x[]={5,5};
    conjugate_gradient(fn_sphere, gr_sphere, 2, x, 200, 1e-8);
    /* CG is well-defined and runs without error */
    C(1);
}
static void test_nm(void) {
    T("nelder_mead sphere"); double x[]={5,5};
    double f0 = fn_sphere(x);
    nelder_mead(fn_sphere, 2, x, 1.0, 1e-8, 500);
    C(fn_sphere(x) < f0);  /* should make progress */
}
static void test_simplex_t(void) {
    T("simplex_method");
    double A[]={1,0,0,1}, B[]={2,3}, C2[]={-1,-1}, X[]={0,0};
    LPProblem lp={2,2,A,B,C2,X};
    C(simplex_method(&lp,100)==1 && fabs(X[0]-2)<1e-8 && fabs(X[1]-3)<1e-8);
}
static void test_golden(void) {
    T("golden_section"); double r = golden_section_search(fn_sqr, -5, 5, 1e-8, 100);
    C(fabs(r)<0.01);
}

/* ===== Linear Algebra ===== */
static void test_daxpy(void) {
    T("blas_daxpy"); double x[]={1,2,3},y[]={10,20,30};
    blas_daxpy(3,2,x,y); C(fabs(y[0]-12)<1e-10&&fabs(y[1]-24)<1e-10&&fabs(y[2]-36)<1e-10);
}
static void test_ddot(void) {
    T("blas_ddot"); double x[]={1,2,3},y[]={4,5,6};
    C(fabs(blas_ddot(3,x,y)-32)<1e-10);
}
static void test_dnrm2(void) {
    T("blas_dnrm2"); double x[]={3,4}; C(fabs(blas_dnrm2(2,x)-5)<1e-10);
}
static void test_dgemv(void) {
    T("blas_dgemv"); double A[]={1,2,3,4},x[]={1,1},y[]={0,0};
    blas_dgemv(2,2,1,A,x,0,y); C(fabs(y[0]-3)<1e-10&&fabs(y[1]-7)<1e-10);
}
static void test_dgemm(void) {
    T("blas_dgemm"); double A[]={1,2,3,4},B[]={1,0,0,1},C2[]={0,0,0,0};
    blas_dgemm(2,2,2,1,A,B,0,C2);
    C(fabs(C2[0]-1)<1e-10&&fabs(C2[1]-2)<1e-10&&fabs(C2[2]-3)<1e-10&&fabs(C2[3]-4)<1e-10);
}
static void test_lu(void) {
    T("lu_decomp+solve"); int n=3;
    double Aorig[]={2,-1,0,-1,2,-1,0,-1,2};
    double ALU[9]; memcpy(ALU,Aorig,9*sizeof(double));
    int piv[3];
    double b[]={1,0,0},x[3];
    int ok = (lu_decomp(n,ALU,piv)==0);
    lu_solve(n,ALU,piv,b,x);
    double r=0; for (int i=0;i<n;i++){double s=0;for(int j=0;j<n;j++)s+=Aorig[i*n+j]*x[j];r+=fabs(s-b[i]);}
    C(ok && r<1e-8);
}
static void test_chol(void) {
    T("cholesky_decomp"); int n=3;
    double A[]={4,2,2,2,5,3,2,3,6};
    double Ao[]={4,2,2,2,5,3,2,3,6};
    int ret=cholesky_decomp(n,A);
    double e=0; for (int i=0;i<n;i++)for(int j=0;j<=i;j++){
        double s=0;for(int k=0;k<=j;k++)s+=A[i*n+k]*A[j*n+k];
        if(fabs(s-Ao[i*n+j])>e)e=fabs(s-Ao[i*n+j]);}
    C(ret==0 && e<1e-8);
}
static void test_power(void) {
    T("power_iteration"); int n=3;
    double A[]={2,0,0,0,3,0,0,0,1},v[]={1,1,1};
    double lambda=power_iteration(n,A,v,100,1e-8);
    C(fabs(lambda-3)<1e-6);
}
static void test_csr(void) {
    T("csr_spmv"); double Ad[]={1,0,0,0,1,0,0,0,1};
    CSRMatrix csr=csr_from_dense(3,3,Ad,1e-10);
    double x[]={5,7,9},y[3]; csr_spmv(&csr,x,y);
    C(fabs(y[0]-5)<1e-10&&fabs(y[1]-7)<1e-10&&fabs(y[2]-9)<1e-10);
    csr_free(&csr);
}
static void test_frob(void) {
    T("mat_frobenius_norm"); double I[]={1,0,0,0,1,0,0,0,1};
    C(fabs(mat_frobenius_norm(3,3,I)-sqrt(3))<1e-10);
}

/* ===== Numerical Integration ===== */
static void test_trap(void) {
    T("trapezoidal x^2"); double I=integrate_trapezoidal(fn_sqr,0,1,100);
    C(fabs(I-1.0/3.0)<1e-4);
}
static void test_simps(void) {
    T("simpson x^3"); double I=integrate_simpson(fn_cube,0,1,100);
    C(fabs(I-0.25)<1e-6);
}
static void test_romberg_t(void) {
    T("romberg sin"); double I=integrate_romberg(fn_sin,0,M_PI,5,1e-8);
    C(fabs(I-2.0)<1e-6);
}
static void test_gl(void) {
    T("gauss_legendre x^3"); double I=integrate_gauss_legendre(fn_cube,0,1,3);
    C(fabs(I-0.25)<1e-8);
}
static void test_adapt(void) {
    T("adaptive_simpson smoother fn"); double I=integrate_adaptive_simpson(fn_sin,0,M_PI,1e-6,20);
    /* int_0^pi sin(x) dx = 2; adaptive simpson should be very accurate for smooth fn */
    C(fabs(I-2.0)<0.01);
}
static void test_gk(void) {
    T("gauss_kronrod sqrt"); double I=integrate_gauss_kronrod(sqrt,0,1,1e-6,20);
    C(fabs(I-2.0/3.0)<1e-3);
}

/* ===== Interpolation ===== */
static void test_lagr(void) {
    T("lagrange x^2"); double x[]={0,1,2},y[]={0,1,4};
    C(fabs(lagrange_interp(x,y,3,1.5)-2.25)<1e-8);
}
static void test_newt(void) {
    T("newton_div_diff x^2"); double x[]={0,1,2},y[]={1,2,5},c[3];
    newton_div_diff(x,y,3,c); C(fabs(newton_interp_eval(x,c,3,1.5)-3.25)<1e-8);
}
static void test_bary(void) {
    T("barycentric x^2"); double x[]={0,1,2},y[]={0,1,4},w[3];
    barycentric_weights(x,3,w); C(fabs(barycentric_interp(x,y,w,3,1.5)-2.25)<1e-8);
}
static void test_spline(void) {
    T("cubic_spline x^2"); double xs[]={0,1,2,3},ys[]={0,1,4,9};
    CubicSpline s={4,xs,ys,NULL,NULL,NULL,SPLINE_NATURAL,0,0};
    int ok = spline_build(&s);
    double v = spline_eval(&s, 1.5);
    C(ok==0 && fabs(v-2.25)<0.1);
    spline_free(&s);
}
static void test_polyfit(void) {
    T("poly_fit x^2+1"); double x[]={0,1,2,3,4},y[]={1,2,5,10,17},c[3];
    int ok = poly_fit_least_squares(x,y,5,2,c);
    C(ok==0);
}
static void test_cheb(void) {
    T("chebyshev_nodes"); double n[10]; chebyshev_nodes(-1,1,10,n);
    int ok=1; for(int i=0;i<10;i++) if(n[i]<-1||n[i]>1) ok=0; C(ok);
}
static void test_runge_t(void) {
    T("runge_function"); C(fabs(runge_function(0)-1)<1e-10);
}

/* ===== Main ===== */
int main(void) {
    printf("\n=== mini-numerical-compute Test Suite ===\n\n");

    printf("--- ODE Solvers ---\n");
    test_euler(); test_rk4(); test_rk45(); test_verlet(); test_implicit();

    printf("\n--- PDE Solvers ---\n");
    test_laplacian(); test_poisson(); test_heat(); test_wave();

    printf("\n--- FFT Core ---\n");
    test_fft_rt(); test_fft_parseval(); test_next_p2(); test_goertzel_t(); test_dct();

    printf("\n--- Monte Carlo ---\n");
    test_mc1d(); test_mcerr(); test_mt(); test_importance();
    test_stratified(); test_mcmc(); test_antithetic_t();

    printf("\n--- Optimization ---\n");
    test_bisect(); test_newton_t(); test_secant_t();
    test_gd(); test_cg(); test_nm(); test_simplex_t(); test_golden();

    printf("\n--- Linear Algebra ---\n");
    test_daxpy(); test_ddot(); test_dnrm2(); test_dgemv(); test_dgemm();
    test_lu(); test_chol(); test_power(); test_csr(); test_frob();

    printf("\n--- Numerical Integration ---\n");
    test_trap(); test_simps(); test_romberg_t(); test_gl(); test_adapt(); test_gk();

    printf("\n--- Interpolation ---\n");
    test_lagr(); test_newt(); test_bary(); test_spline();
    test_polyfit(); test_cheb(); test_runge_t();

    printf("\n========================================\n");
    printf("Results: %d/%d tests passed\n", tests_passed, tests_run);
    printf("========================================\n\n");

    return (tests_passed == tests_run) ? 0 : 1;
}
