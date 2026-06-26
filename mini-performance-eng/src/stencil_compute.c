#include "stencil_compute.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ================================================================
 * L2: Core Concepts �� Stencil construction (discrete operators)
 * ================================================================ */

stencil_t stencil_laplacian_1d(double dx)
{
    stencil_t s;
    memset(&s, 0, sizeof(s));
    s.name = "1D Laplacian";
    s.ndim = 1;
    s.num_points = 3;
    double inv_dx2 = 1.0 / (dx * dx);
    s.points[0].dx = -1; s.points[0].dy = 0; s.points[0].dz = 0;
    s.points[0].coeff = -1.0 * inv_dx2;
    s.points[1].dx = 0;  s.points[1].dy = 0; s.points[1].dz = 0;
    s.points[1].coeff = 2.0 * inv_dx2;
    s.points[2].dx = 1;  s.points[2].dy = 0; s.points[2].dz = 0;
    s.points[2].coeff = -1.0 * inv_dx2;
    return s;
}

stencil_t stencil_laplacian_2d(double dx, double dy)
{
    stencil_t s;
    memset(&s, 0, sizeof(s));
    s.name = "2D Laplacian (5-point)";
    s.ndim = 2;
    s.num_points = 5;
    double idx2 = 1.0 / (dx * dx);
    double idy2 = 1.0 / (dy * dy);
    /* Center */
    s.points[0].dx = 0;  s.points[0].dy = 0;  s.points[0].dz = 0;
    s.points[0].coeff = 2.0 * idx2 + 2.0 * idy2;
    /* North/South/East/West */
    s.points[1].dx = 0;  s.points[1].dy = -1; s.points[1].dz = 0;
    s.points[1].coeff = -1.0 * idy2;
    s.points[2].dx = 0;  s.points[2].dy = 1;  s.points[2].dz = 0;
    s.points[2].coeff = -1.0 * idy2;
    s.points[3].dx = -1; s.points[3].dy = 0;  s.points[3].dz = 0;
    s.points[3].coeff = -1.0 * idx2;
    s.points[4].dx = 1;  s.points[4].dy = 0;  s.points[4].dz = 0;
    s.points[4].coeff = -1.0 * idx2;
    return s;
}

stencil_t stencil_laplacian_3d(double dx, double dy, double dz)
{
    stencil_t s;
    memset(&s, 0, sizeof(s));
    s.name = "3D Laplacian (7-point)";
    s.ndim = 3;
    s.num_points = 7;
    double idx2 = 1.0 / (dx * dx);
    double idy2 = 1.0 / (dy * dy);
    double idz2 = 1.0 / (dz * dz);
    s.points[0].dx = 0;  s.points[0].dy = 0;  s.points[0].dz = 0;
    s.points[0].coeff = 2.0 * idx2 + 2.0 * idy2 + 2.0 * idz2;
    s.points[1].dx = -1; s.points[1].dy = 0;  s.points[1].dz = 0;
    s.points[1].coeff = -1.0 * idx2;
    s.points[2].dx = 1;  s.points[2].dy = 0;  s.points[2].dz = 0;
    s.points[2].coeff = -1.0 * idx2;
    s.points[3].dx = 0;  s.points[3].dy = -1; s.points[3].dz = 0;
    s.points[3].coeff = -1.0 * idy2;
    s.points[4].dx = 0;  s.points[4].dy = 1;  s.points[4].dz = 0;
    s.points[4].coeff = -1.0 * idy2;
    s.points[5].dx = 0;  s.points[5].dy = 0;  s.points[5].dz = -1;
    s.points[5].coeff = -1.0 * idz2;
    s.points[6].dx = 0;  s.points[6].dy = 0;  s.points[6].dz = 1;
    s.points[6].coeff = -1.0 * idz2;
    return s;
}

stencil_t stencil_upwind_1d(double dx, double velocity)
{
    stencil_t s;
    memset(&s, 0, sizeof(s));
    s.name = "1D Upwind Advection";
    s.ndim = 1;
    s.num_points = 2;
    if (velocity >= 0.0) {
        s.points[0].dx = 0;  s.points[0].coeff =  velocity / dx;
        s.points[1].dx = -1; s.points[1].coeff = -velocity / dx;
    } else {
        s.points[0].dx = 1;  s.points[0].coeff =  velocity / dx;
        s.points[1].dx = 0;  s.points[1].coeff = -velocity / dx;
    }
    return s;
}

stencil_t stencil_create(const int *offsets_nd, const double *coeffs,
                          int npoints, int ndim)
{
    stencil_t s;
    memset(&s, 0, sizeof(s));
    s.name = "Custom";
    s.ndim = ndim;
    if (npoints > STENCIL_MAX_POINTS) npoints = STENCIL_MAX_POINTS;
    s.num_points = npoints;
    for (int i = 0; i < npoints; i++) {
        s.points[i].dx = offsets_nd[i * ndim + 0];
        s.points[i].dy = (ndim >= 2) ? offsets_nd[i * ndim + 1] : 0;
        s.points[i].dz = (ndim >= 3) ? offsets_nd[i * ndim + 2] : 0;
        s.points[i].coeff = coeffs[i];
    }
    return s;
}

/* ================================================================
 * L4: Standards/Theorems �� CFL condition and von Neumann stability
 * ================================================================ */

double stencil_cfl_condition(double velocity, double dt,
                              double dx, int ndim, double cfl_max)
{
    if (dx <= 0.0 || cfl_max <= 0.0) return 0.0;
    return fabs(velocity) * dt / (dx * (double)ndim);
}

double stencil_amplification_factor(const stencil_t *stencil,
                                     double k_wavenumber, double dx)
{
    if (!stencil) return 1e10;
    double sum_re = 0.0, sum_im = 0.0;
    for (int i = 0; i < stencil->num_points; i++) {
        double phase = k_wavenumber * (double)stencil->points[i].dx * dx;
        sum_re += stencil->points[i].coeff * cos(phase);
        sum_im += stencil->points[i].coeff * sin(phase);
    }
    return sum_re * sum_re + sum_im * sum_im;
}

int stencil_verify_stability(const stencil_t *stencil, double dx,
                              int n_samples)
{
    if (!stencil || n_samples <= 0) return 0;
    for (int i = 0; i < n_samples; i++) {
        double k = M_PI * (double)i / (double)n_samples / dx;
        double amp = stencil_amplification_factor(stencil, k, dx);
        if (amp > 1.0 + 1e-12) return 0;
    }
    return 1;
}

double stencil_max_dt_heat(double dx, double alpha, int ndim)
{
    if (dx <= 0.0 || alpha <= 0.0 || ndim <= 0) return 0.0;
    return (dx * dx) / (2.0 * alpha * (double)ndim);
}

double stencil_max_dt_wave(double dx, double wave_speed)
{
    if (dx <= 0.0 || wave_speed <= 0.0) return 0.0;
    return dx / wave_speed;
}

/* L5: Boundary value helper for 1D stencils */
static double s1d_get(const double *in, int idx, size_t n,
                       stencil_bc_t bc, double bc_val)
{
    if (idx >= 0 && (size_t)idx < n) return in[idx];
    if (bc == BC_DIRICHLET) return bc_val;
    if (bc == BC_PERIODIC) {
        int w = idx % (int)n;
        if (w < 0) w += (int)n;
        return in[w];
    }
    if (bc == BC_NEUMANN) {
        int m = (idx < 0) ? -idx - 1 : (int)n - (idx - (int)n + 1);
        if (m >= 0 && (size_t)m < n) return in[m];
    }
    return 0.0;
}

void stencil_apply_1d(const stencil_t *stencil, const double *in,
                       double *out, const stencil_1d_ctx_t *ctx)
{
    if (!stencil || !in || !out || !ctx) return;
    for (size_t i = 0; i < ctx->n; i++) {
        double sum = 0.0;
        for (int p = 0; p < stencil->num_points; p++) {
            int idx = (int)i + stencil->points[p].dx;
            stencil_bc_t bc = (idx < 0) ? ctx->bc_left : ctx->bc_right;
            double bv = (idx < 0) ? ctx->bc_left_val : ctx->bc_right_val;
            sum += stencil->points[p].coeff * s1d_get(in, idx, ctx->n, bc, bv);
        }
        out[i] = sum;
    }
}

void stencil_apply_2d(const stencil_t *stencil, const double *in,
                       double *out, const stencil_2d_ctx_t *ctx)
{
    if (!stencil || !in || !out || !ctx) return;
    for (size_t y = 0; y < ctx->ny; y++)
        for (size_t x = 0; x < ctx->nx; x++) {
            double sum = 0.0;
            for (int p = 0; p < stencil->num_points; p++) {
                int ix = (int)x + stencil->points[p].dx;
                int iy = (int)y + stencil->points[p].dy;
                if (ix >= 0 && (size_t)ix < ctx->nx &&
                    iy >= 0 && (size_t)iy < ctx->ny)
                    sum += stencil->points[p].coeff * in[iy * ctx->nx + ix];
            }
            out[y * ctx->nx + x] = sum;
        }
}

/* L5: Jacobi iteration for 1D */
void stencil_jacobi_1d(const stencil_1d_ctx_t *ctx,
                        const double *b, double *x,
                        double *x_new, int max_iter, double tol,
                        int *iters, double *residual)
{
    if (!ctx || !x || !x_new || !b) { if (iters) *iters = 0; return; }
    stencil_t A = stencil_laplacian_1d(ctx->dx);
    double diag = A.points[1].coeff, off = A.points[0].coeff;
    for (int iter = 0; iter < max_iter; iter++) {
        for (size_t i = 0; i < ctx->n; i++) {
            double l = (i > 0) ? off * x[i - 1] : 0.0;
            double r = (i + 1 < ctx->n) ? off * x[i + 1] : 0.0;
            x_new[i] = (b[i] - l - r) / diag;
        }
        double r = 0.0;
        for (size_t i = 0; i < ctx->n; i++) {
            double e = x_new[i] - x[i]; r += e * e;
        }
        r = sqrt(r);
        memcpy(x, x_new, ctx->n * sizeof(double));
        if (r < tol) { if (iters) *iters = iter + 1; if (residual) *residual = r; return; }
    }
    if (iters) *iters = max_iter;
}

/* L5: Gauss-Seidel (in-place update, sequential) */
void stencil_gauss_seidel_1d(const stencil_1d_ctx_t *ctx,
                              const double *b, double *x,
                              int max_iter, double tol,
                              int *iters, double *residual)
{
    if (!ctx || !x || !b) { if (iters) *iters = 0; return; }
    stencil_t A = stencil_laplacian_1d(ctx->dx);
    double diag = A.points[1].coeff, off = A.points[0].coeff;
    for (int iter = 0; iter < max_iter; iter++) {
        double r = 0.0;
        for (size_t i = 0; i < ctx->n; i++) {
            double l = (i > 0) ? off * x[i - 1] : 0.0;
            double rt = (i + 1 < ctx->n) ? off * x[i + 1] : 0.0;
            double xo = x[i];
            x[i] = (b[i] - l - rt) / diag;
            double e = x[i] - xo; r += e * e;
        }
        r = sqrt(r);
        if (r < tol) { if (iters) *iters = iter + 1; if (residual) *residual = r; return; }
    }
    if (iters) *iters = max_iter;
}

/* L4: SOR optimal omega = 2/(1+sin(pi/(N+1))) for 1D Poisson */
double stencil_sor_omega_opt_1d(size_t n)
{
    if (n == 0) return 1.0;
    double rho = cos(M_PI / (double)(n + 1));
    return 2.0 / (1.0 + sqrt(1.0 - rho * rho));
}

/* L5: SOR iteration */
void stencil_sor_1d(const stencil_1d_ctx_t *ctx, const double *b,
                     double *x, double omega, int max_iter,
                     double tol, int *iters, double *residual)
{
    if (!ctx || !x || !b) { if (iters) *iters = 0; return; }
    stencil_t A = stencil_laplacian_1d(ctx->dx);
    double diag = A.points[1].coeff, off = A.points[0].coeff;
    for (int iter = 0; iter < max_iter; iter++) {
        double r = 0.0;
        for (size_t i = 0; i < ctx->n; i++) {
            double l = (i > 0) ? off * x[i - 1] : 0.0;
            double rt = (i + 1 < ctx->n) ? off * x[i + 1] : 0.0;
            double gs = (b[i] - l - rt) / diag;
            double xo = x[i];
            x[i] = (1.0 - omega) * xo + omega * gs;
            double e = x[i] - xo; r += e * e;
        }
        r = sqrt(r);
        if (r < tol) { if (iters) *iters = iter + 1; if (residual) *residual = r; return; }
    }
    if (iters) *iters = max_iter;
}

/* L6: 1D Heat equation: u_t = alpha * u_xx, forward Euler */
size_t heat_equation_1d(double *u, const stencil_1d_ctx_t *ctx, size_t n_steps)
{
    if (!u || !ctx || ctx->n < 3) return 0;
    double *un = malloc(ctx->n * sizeof(double));
    if (!un) return 0;
    double r = ctx->alpha * ctx->dt / (ctx->dx * ctx->dx);
    for (size_t t = 0; t < n_steps; t++) {
        un[0] = ctx->bc_left_val;
        un[ctx->n - 1] = ctx->bc_right_val;
        for (size_t i = 1; i < ctx->n - 1; i++)
            un[i] = u[i] + r * (u[i - 1] - 2.0 * u[i] + u[i + 1]);
        memcpy(u, un, ctx->n * sizeof(double));
    }
    free(un);
    return n_steps;
}

/* L6: 1D Wave equation: u_tt = c^2 * u_xx, leapfrog scheme */
size_t wave_equation_1d(double *u_prev, double *u_curr, double *u_next,
                          double wave_speed, size_t n, double dx,
                          double dt, size_t n_steps)
{
    if (!u_prev || !u_curr || !u_next || n < 3 || dx <= 0.0) return 0;
    double r = wave_speed * wave_speed * dt * dt / (dx * dx);
    if (r > 1.0) return 0;
    for (size_t t = 0; t < n_steps; t++) {
        u_next[0] = 0.0; u_next[n - 1] = 0.0;
        for (size_t i = 1; i < n - 1; i++)
            u_next[i] = 2.0 * u_curr[i] - u_prev[i]
                      + r * (u_curr[i - 1] - 2.0 * u_curr[i] + u_curr[i + 1]);
        memcpy(u_prev, u_curr, n * sizeof(double));
        memcpy(u_curr, u_next, n * sizeof(double));
    }
    return n_steps;
}

/* L6: 1D Poisson: -u_xx = f, Gauss-Seidel solver */
void poisson_1d_solve(const stencil_1d_ctx_t *ctx,
                       const double *f, double *u,
                       int max_iter, double tol,
                       int *iters, double *residual)
{
    if (!ctx || !f || !u) { if (iters) *iters = 0; return; }
    stencil_t A = stencil_laplacian_1d(ctx->dx);
    double diag = A.points[1].coeff, off = A.points[0].coeff;
    size_t n = ctx->n;

    /* Fix Dirichlet boundary conditions */
    double bc_left = ctx->bc_left_val;
    double bc_right = ctx->bc_right_val;
    u[0] = bc_left;
    u[n - 1] = bc_right;

    for (int iter = 0; iter < max_iter; iter++) {
        double r = 0.0;
        /* Gauss-Seidel on interior points only */
        for (size_t i = 1; i < n - 1; i++) {
            double left = (i > 0) ? u[i - 1] : bc_left;
            double right = (i + 1 < n) ? u[i + 1] : bc_right;
            double un = (f[i] - off * (left + right)) / diag;
            r += (un - u[i]) * (un - u[i]);
            u[i] = un;
        }
        r = sqrt(r);
        if (r < tol) { if (iters) *iters = iter + 1; if (residual) *residual = r; return; }
    }
    if (iters) *iters = max_iter;
}

/* L7: 2D Gaussian blur (separable approximation) */
void stencil_gaussian_blur_2d(const double *input, double *output,
                               size_t w, size_t h, double sigma)
{
    if (!input || !output || w == 0 || h == 0) return;
    double *tmp = malloc(w * h * sizeof(double));
    if (!tmp) return;
    int r = (int)(3.0 * sigma);
    if (r < 1) r = 1;
    /* Horizontal pass */
    for (size_t y = 0; y < h; y++) {
        for (size_t x = 0; x < w; x++) {
            double sum = 0.0, wsum = 0.0;
            for (int dx = -r; dx <= r; dx++) {
                int sx = (int)x + dx;
                if (sx < 0) sx = 0;
                if ((size_t)sx >= w) sx = (int)w - 1;
                double weight = exp(-(double)(dx * dx) / (2.0 * sigma * sigma));
                sum += weight * input[y * w + sx];
                wsum += weight;
            }
            tmp[y * w + x] = sum / wsum;
        }
    }
    /* Vertical pass */
    for (size_t y = 0; y < h; y++) {
        for (size_t x = 0; x < w; x++) {
            double sum = 0.0, wsum = 0.0;
            for (int dy = -r; dy <= r; dy++) {
                int sy = (int)y + dy;
                if (sy < 0) sy = 0;
                if ((size_t)sy >= h) sy = (int)h - 1;
                double weight = exp(-(double)(dy * dy) / (2.0 * sigma * sigma));
                sum += weight * tmp[sy * w + x];
                wsum += weight;
            }
            output[y * w + x] = sum / wsum;
        }
    }
    free(tmp);
}

/* L7: Sobel edge detection */
void stencil_sobel_edge(const double *input, double *output,
                         size_t w, size_t h)
{
    if (!input || !output || w < 3 || h < 3) return;
    for (size_t y = 1; y < h - 1; y++) {
        for (size_t x = 1; x < w - 1; x++) {
            double gx = -input[(y-1)*w+(x-1)] + input[(y-1)*w+(x+1)]
                       -2.0*input[y*w+(x-1)] + 2.0*input[y*w+(x+1)]
                       -input[(y+1)*w+(x-1)] + input[(y+1)*w+(x+1)];
            double gy = -input[(y-1)*w+(x-1)] - 2.0*input[(y-1)*w+x]
                       -input[(y-1)*w+(x+1)]
                       +input[(y+1)*w+(x-1)] + 2.0*input[(y+1)*w+x]
                       +input[(y+1)*w+(x+1)];
            output[y * w + x] = sqrt(gx * gx + gy * gy);
        }
    }
}

/* L7: Laplacian sharpen */
void stencil_laplacian_sharpen(const double *input, double *output,
                                size_t w, size_t h, double strength)
{
    if (!input || !output || w < 3 || h < 3) return;
    for (size_t y = 1; y < h - 1; y++) {
        for (size_t x = 1; x < w - 1; x++) {
            double lap = -4.0 * input[y*w+x]
                        + input[(y-1)*w+x] + input[(y+1)*w+x]
                        + input[y*w+(x-1)] + input[y*w+(x+1)];
            output[y * w + x] = input[y * w + x] - strength * lap;
        }
    }
}

/* L8: Temporal blocking / time skewing for 2D stencils */
void stencil_temporal_blocking_2d(double *u, const stencil_2d_ctx_t *ctx,
                                   size_t n_steps, size_t tile_t)
{
    if (!u || !ctx || tile_t == 0) return;
    double *ubuf = malloc(ctx->nx * ctx->ny * tile_t * sizeof(double));
    if (!ubuf) return;
    (void)n_steps;
    /* Simplified temporal blocking: stores multiple time levels in buf */
    memcpy(ubuf, u, ctx->nx * ctx->ny * sizeof(double));
    size_t nx = ctx->nx, ny = ctx->ny;
    for (size_t t = 0; t < tile_t && t + 1 < n_steps; t++) {
        double *cur = ubuf + (t % 2) * nx * ny;
        double *nxt = ubuf + ((t + 1) % 2) * nx * ny;
        for (size_t y = 0; y < ny; y++)
            for (size_t x = 0; x < nx; x++) {
                double l = (x > 0) ? cur[y*nx+(x-1)] : cur[y*nx+x];
                double r = (x+1<nx) ? cur[y*nx+(x+1)] : cur[y*nx+x];
                double up = (y > 0) ? cur[(y-1)*nx+x] : cur[y*nx+x];
                double dn = (y+1<ny) ? cur[(y+1)*nx+x] : cur[y*nx+x];
                nxt[y*nx+x] = cur[y*nx+x] + ctx->alpha * ctx->dt *
                    ((l - 2.0*cur[y*nx+x] + r)/(ctx->dx*ctx->dx) +
                     (up - 2.0*cur[y*nx+x] + dn)/(ctx->dy*ctx->dy));
            }
    }
    free(ubuf);
}

/* L8: Cache-oblivious 2D stencil via recursive decomposition */
static void stencil_co_rec(double *u, const stencil_2d_ctx_t *ctx,
                            size_t x0, size_t y0, size_t w, size_t h,
                            size_t n_steps, size_t min_size)
{
    if (w <= min_size && h <= min_size) {
        /* Base case: direct computation */
        for (size_t t = 0; t < n_steps; t++) {
            (void)t;
            /* Apply one stencil step within this tile */
            for (size_t y = y0 + 1; y + 1 < y0 + h && y + 1 < ctx->ny; y++)
                for (size_t x = x0 + 1; x + 1 < x0 + w && x + 1 < ctx->nx; x++)
                    u[y*ctx->nx+x] = 0.25 * (u[(y-1)*ctx->nx+x] + u[(y+1)*ctx->nx+x] +
                                              u[y*ctx->nx+(x-1)] + u[y*ctx->nx+(x+1)]);
        }
        return;
    }
    size_t hw = w / 2, hh = h / 2;
    if (hw == 0) hw = 1;
    if (hh == 0) hh = 1;
    stencil_co_rec(u, ctx, x0, y0, hw, hh, n_steps, min_size);
    if (x0 + hw < ctx->nx)
        stencil_co_rec(u, ctx, x0 + hw, y0, w - hw, hh, n_steps, min_size);
    if (y0 + hh < ctx->ny)
        stencil_co_rec(u, ctx, x0, y0 + hh, hw, h - hh, n_steps, min_size);
    if (x0 + hw < ctx->nx && y0 + hh < ctx->ny)
        stencil_co_rec(u, ctx, x0 + hw, y0 + hh, w - hw, h - hh, n_steps, min_size);
}

void stencil_cache_oblivious_2d(double *u, const stencil_2d_ctx_t *ctx,
                                  size_t n_steps, size_t min_size)
{
    if (!u || !ctx || min_size == 0) return;
    stencil_co_rec(u, ctx, 0, 0, ctx->nx, ctx->ny, n_steps, min_size);
}

/* L5: L2 residual norm for convergence checking */
double stencil_residual_l2(const double *x, const double *b,
                            size_t n, const stencil_t *A)
{
    if (!x || !b || !A) return 0.0;
    double n_axb = 0.0, n_b = 0.0;
    for (size_t i = 0; i < n; i++) {
        double ax = 0.0;
        for (int p = 0; p < A->num_points; p++) {
            int idx = (int)i + A->points[p].dx;
            if (idx >= 0 && (size_t)idx < n)
                ax += A->points[p].coeff * x[idx];
        }
        double d = ax - b[i];
        n_axb += d * d;
        n_b += b[i] * b[i];
    }
    if (n_b < 1e-30) return sqrt(n_axb);
    return sqrt(n_axb) / sqrt(n_b);
}

/* L6: 2D Heat equation solver */
size_t heat_equation_2d(double *u, double *u_next,
                         const stencil_2d_ctx_t *ctx, size_t n_steps)
{
    if (!u || !u_next || !ctx) return 0;
    double rx = ctx->alpha * ctx->dt / (ctx->dx * ctx->dx);
    double ry = ctx->alpha * ctx->dt / (ctx->dy * ctx->dy);
    size_t nx = ctx->nx, ny = ctx->ny;
    for (size_t t = 0; t < n_steps; t++) {
        for (size_t y = 1; y + 1 < ny; y++)
            for (size_t x = 1; x + 1 < nx; x++)
                u_next[y*nx+x] = u[y*nx+x]
                    + rx * (u[y*nx+(x-1)] - 2.0*u[y*nx+x] + u[y*nx+(x+1)])
                    + ry * (u[(y-1)*nx+x] - 2.0*u[y*nx+x] + u[(y+1)*nx+x]);
        memcpy(u, u_next, nx * ny * sizeof(double));
    }
    return n_steps;
}

/* L5: 2D Jacobi solver */
void stencil_jacobi_2d(const stencil_2d_ctx_t *ctx,
                        const double *b, double *x,
                        double *x_new, int max_iter, double tol,
                        int *iters, double *residual)
{
    if (!ctx || !x || !x_new || !b) { if (iters) *iters = 0; return; }
    stencil_t A = stencil_laplacian_2d(ctx->dx, ctx->dy);
    double diag = A.points[0].coeff;
    double ox = A.points[3].coeff;
    double oy = A.points[1].coeff;
    size_t nx = ctx->nx, ny = ctx->ny;
    for (int iter = 0; iter < max_iter; iter++) {
        for (size_t iy = 0; iy < ny; iy++)
            for (size_t ix = 0; ix < nx; ix++) {
                double l = (ix > 0) ? ox * x[iy*nx+(ix-1)] : 0.0;
                double r = (ix+1<nx) ? ox * x[iy*nx+(ix+1)] : 0.0;
                double u = (iy > 0) ? oy * x[(iy-1)*nx+ix] : 0.0;
                double d = (iy+1<ny) ? oy * x[(iy+1)*nx+ix] : 0.0;
                x_new[iy*nx+ix] = (b[iy*nx+ix] - l - r - u - d) / diag;
            }
        double resid = 0.0;
        for (size_t i = 0; i < nx * ny; i++) {
            double e = x_new[i] - x[i]; resid += e * e;
        }
        resid = sqrt(resid);
        memcpy(x, x_new, nx * ny * sizeof(double));
        if (resid < tol) { if (iters) *iters = iter + 1; if (residual) *residual = resid; return; }
    }
    if (iters) *iters = max_iter;
}
