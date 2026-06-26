#ifndef STENCIL_COMPUTE_H
#define STENCIL_COMPUTE_H

#include <stddef.h>
#include <stdint.h>

#define STENCIL_MAX_POINTS 27
#define STENCIL_MAX_DIM 3

typedef enum {
    BC_DIRICHLET,
    BC_NEUMANN,
    BC_PERIODIC,
    BC_ABSORBING
} stencil_bc_t;

typedef struct {
    int dx, dy, dz;
    double coeff;
} stencil_point_t;

typedef struct {
    stencil_point_t points[STENCIL_MAX_POINTS];
    int num_points;
    int ndim;
    const char *name;
} stencil_t;

typedef struct {
    size_t n;
    double dx;
    double dt;
    double alpha;
    stencil_bc_t bc_left;
    stencil_bc_t bc_right;
    double bc_left_val;
    double bc_right_val;
} stencil_1d_ctx_t;

typedef struct {
    size_t nx, ny;
    double dx, dy;
    double dt;
    double alpha;
    stencil_bc_t bc_bounds[4];
    double bc_vals[4];
} stencil_2d_ctx_t;

typedef struct {
    size_t nx, ny, nz;
    double dx, dy, dz;
    double dt;
    double alpha;
    int tiled;
    int tile_t;
} stencil_3d_ctx_t;

stencil_t stencil_laplacian_1d(double dx);
stencil_t stencil_laplacian_2d(double dx, double dy);
stencil_t stencil_laplacian_3d(double dx, double dy, double dz);
stencil_t stencil_upwind_1d(double dx, double velocity);
stencil_t stencil_create(const int *offsets_nd, const double *coeffs,
                          int npoints, int ndim);

double stencil_cfl_condition(double velocity, double dt,
                              double dx, int ndim, double cfl_max);
double stencil_amplification_factor(const stencil_t *stencil,
                                     double k_wavenumber, double dx);
int stencil_verify_stability(const stencil_t *stencil, double dx,
                              int n_samples);

void stencil_apply_1d(const stencil_t *stencil, const double *in,
                       double *out, const stencil_1d_ctx_t *ctx);
void stencil_apply_2d(const stencil_t *stencil, const double *in,
                       double *out, const stencil_2d_ctx_t *ctx);

void stencil_jacobi_1d(const stencil_1d_ctx_t *ctx,
                        const double *b, double *x,
                        double *x_new, int max_iter, double tol,
                        int *iters, double *residual);
void stencil_gauss_seidel_1d(const stencil_1d_ctx_t *ctx,
                              const double *b, double *x,
                              int max_iter, double tol,
                              int *iters, double *residual);
void stencil_sor_1d(const stencil_1d_ctx_t *ctx, const double *b,
                     double *x, double omega, int max_iter,
                     double tol, int *iters, double *residual);
double stencil_sor_omega_opt_1d(size_t n);
void stencil_jacobi_2d(const stencil_2d_ctx_t *ctx,
                        const double *b, double *x,
                        double *x_new, int max_iter, double tol,
                        int *iters, double *residual);

size_t heat_equation_1d(double *u, const stencil_1d_ctx_t *ctx,
                         size_t n_steps);
size_t heat_equation_2d(double *u, double *u_next,
                         const stencil_2d_ctx_t *ctx, size_t n_steps);
size_t wave_equation_1d(double *u_prev, double *u_curr, double *u_next,
                          double wave_speed, size_t n, double dx,
                          double dt, size_t n_steps);
void poisson_1d_solve(const stencil_1d_ctx_t *ctx,
                       const double *f, double *u,
                       int max_iter, double tol,
                       int *iters, double *residual);

void stencil_gaussian_blur_2d(const double *input, double *output,
                               size_t w, size_t h, double sigma);
void stencil_sobel_edge(const double *input, double *output,
                         size_t w, size_t h);
void stencil_laplacian_sharpen(const double *input, double *output,
                                size_t w, size_t h, double strength);

void stencil_temporal_blocking_2d(double *u, const stencil_2d_ctx_t *ctx,
                                   size_t n_steps, size_t tile_t);
void stencil_cache_oblivious_2d(double *u, const stencil_2d_ctx_t *ctx,
                                  size_t n_steps, size_t min_size);

double stencil_max_dt_heat(double dx, double alpha, int ndim);
double stencil_max_dt_wave(double dx, double wave_speed);
double stencil_residual_l2(const double *x, const double *b,
                            size_t n, const stencil_t *A);

#endif
