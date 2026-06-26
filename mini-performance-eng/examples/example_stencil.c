#include "stencil_compute.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int main(void)
{
    printf("=== Stencil Computation Examples ===\n\n");

    /* 1D Laplacian */
    {
        stencil_t s = stencil_laplacian_1d(0.1);
        printf("1D Laplacian: %d-point stencil\n", s.num_points);
        printf("  coeffs: [%.3f, %.3f, %.3f]\n\n",
               s.points[0].coeff, s.points[1].coeff, s.points[2].coeff);
    }

    /* 2D Laplacian */
    {
        stencil_t s = stencil_laplacian_2d(0.1, 0.1);
        printf("2D Laplacian: %d-point stencil\n", s.num_points);
        printf("  center coeff: %.3f\n\n", s.points[0].coeff);
    }

    /* CFL and stability */
    {
        printf("=== Stability Analysis ===\n");
        stencil_t s = stencil_laplacian_1d(0.1);
        double cfl = stencil_cfl_condition(1.0, 0.01, 0.1, 1, 0.5);
        printf("CFL number (v=1, dt=0.01, dx=0.1): %.3f\n", cfl);

        int stable = stencil_verify_stability(&s, 0.1, 50);
        printf("Laplacian stability: %s\n\n", stable ? "STABLE" : "UNSTABLE");

        double dt_max = stencil_max_dt_heat(0.1, 1.0, 1);
        printf("Max dt for heat eq (dx=0.1): %.6f\n", dt_max);
        double dt_max_w = stencil_max_dt_wave(0.1, 1.0);
        printf("Max dt for wave eq (dx=0.1): %.6f\n\n", dt_max_w);
    }

    /* 1D Heat equation */
    {
        printf("=== 1D Heat Equation ===\n");
        size_t n = 50;
        double *u = malloc(n * sizeof(double));
        for (size_t i = 0; i < n; i++)
            u[i] = sin(M_PI * (double)i / (double)(n - 1));

        stencil_1d_ctx_t ctx = {
            .n = n, .dx = 1.0 / (double)(n - 1),
            .dt = 0.0001, .alpha = 1.0,
            .bc_left = BC_DIRICHLET, .bc_right = BC_DIRICHLET,
            .bc_left_val = 0.0, .bc_right_val = 0.0
        };

        printf("Initial center: %.6f\n", u[n/2]);
        heat_equation_1d(u, &ctx, 500);
        printf("After 500 steps: %.6f (should decay)\n", u[n/2]);
        free(u);
        printf("\n");
    }

    /* 1D Poisson solve */
    {
        printf("=== 1D Poisson: -u'' = 1 ===\n");
        size_t n = 20;
        double *f = malloc(n * sizeof(double));
        double *u_sol = malloc(n * sizeof(double));
        for (size_t i = 0; i < n; i++) {
            f[i] = 1.0;
            u_sol[i] = 0.0;
        }

        stencil_1d_ctx_t ctx = {
            .n = n, .dx = 1.0 / (double)(n - 1),
            .dt = 1.0, .alpha = 1.0,
            .bc_left = BC_DIRICHLET, .bc_right = BC_DIRICHLET,
            .bc_left_val = 0.0, .bc_right_val = 0.0
        };

        int iters = 0;
        double res = 0.0;
        poisson_1d_solve(&ctx, f, u_sol, 2000, 1e-8, &iters, &res);

        printf("Iterations: %d, residual: %.2e\n", iters, res);
        printf("u(L/2) = %.6f (analytic: 0.125)\n", u_sol[n/2]);
        free(f); free(u_sol);
        printf("\n");
    }

    /* SOR omega */
    {
        printf("=== SOR Omega Parameter ===\n");
        for (size_t n = 5; n <= 100; n *= 2) {
            double omega = stencil_sor_omega_opt_1d(n);
            printf("  N=%3zu: omega_opt = %.4f\n", n, omega);
        }
        printf("\n");
    }

    /* 2D Gaussian blur (image processing) */
    {
        printf("=== 2D Gaussian Blur ===\n");
        size_t w = 16, h = 16;
        double *img = malloc(w * h * sizeof(double));
        double *blurred = malloc(w * h * sizeof(double));

        /* Create a simple test image with a bright spot in the middle */
        memset(img, 0, w * h * sizeof(double));
        img[8 * w + 8] = 255.0;

        stencil_gaussian_blur_2d(img, blurred, w, h, 1.5);
        printf("Center pixel: %.1f -> %.1f\n", img[8*w+8], blurred[8*w+8]);
        printf("Neighbor pixel (9,8): %.1f -> %.1f\n",
               img[9*w+8], blurred[9*w+8]);

        free(img); free(blurred);
        printf("\n");
    }

    /* 2D Sobel edge detection */
    {
        printf("=== 2D Sobel Edge Detection ===\n");
        size_t w = 8, h = 8;
        double *img = malloc(w * h * sizeof(double));
        double *edges = malloc(w * h * sizeof(double));

        /* Vertical edge test */
        for (size_t y = 0; y < h; y++)
            for (size_t x = 0; x < w; x++)
                img[y * w + x] = (x < w / 2) ? 0.0 : 255.0;

        stencil_sobel_edge(img, edges, w, h);
        printf("Edge magnitude at (3,3) (left of edge): %.3f\n", edges[3*w+3]);
        printf("Edge magnitude at (4,3) (at edge):     %.3f\n", edges[3*w+4]);

        free(img); free(edges);
        printf("\n");
    }

    /* 1D Wave equation */
    {
        printf("=== 1D Wave Equation ===\n");
        size_t n = 100;
        double *u_prev = calloc(n, sizeof(double));
        double *u_curr = calloc(n, sizeof(double));
        double *u_next = calloc(n, sizeof(double));

        /* Initial pulse */
        for (size_t i = 0; i < n; i++)
            u_curr[i] = exp(-((double)i - (double)n/2.0) *
                              ((double)i - (double)n/2.0) / 100.0);

        double peak_before = u_curr[n/2];
        double dx = 1.0 / (double)(n - 1);
        double dt = 0.5 * dx;

        size_t steps = wave_equation_1d(u_prev, u_curr, u_next, 1.0, n, dx, dt, 100);
        printf("Steps completed: %zu\n", steps);
        printf("Peak before: %.6f, after: %.6f (should spread)\n",
               peak_before, u_curr[n/2]);

        free(u_prev); free(u_curr); free(u_next);
    }

    printf("\nAll stencil examples completed.\n");
    return 0;
}

