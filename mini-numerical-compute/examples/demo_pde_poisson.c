#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "pde_solver.h"
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double rhs_poisson(double* f, int nx, int ny, double dx, double dy) {
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < nx; j++) {
            double x = j*dx, y = i*dy;
            f[i*nx + j] = -2.0 * M_PI * M_PI * sin(M_PI*x) * sin(M_PI*y);
        }
    }
}

int main(void) {
    printf("=== PDE Poisson Solver Demo ===\n\n");

    int nx = 64, ny = 64;
    double Lx = 1.0, Ly = 1.0;
    double dx = Lx / (nx-1), dy = Ly / (ny-1);

    double* f = (double*)malloc(nx*ny * sizeof(double));
    double* u = (double*)calloc(nx*ny, sizeof(double));

    rhs_poisson(f, nx, ny, dx, dy);

    printf("Grid: %dx%d, dx=%.4f, dy=%.4f\n", nx, ny, dx, dy);
    printf("Solving -nabla^2 u = -2*pi^2*sin(pi*x)*sin(pi*y)\n");
    printf("Exact u = sin(pi*x)*sin(pi*y)\n\n");

    printf("1. Jacobi method (50 iterations)...\n");
    pde_poisson_2d(nx, ny, dx, dy, f, u, PDE_Dirichlet, 50, 1e-6, "jacobi");
    double res = pde_residual_2d(u, f, nx, ny, dx, dy);
    printf("   Residual = %e\n", res);
    double err = 0;
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < nx; j++) {
            double exact = sin(M_PI*j*dx) * sin(M_PI*i*dy);
            err += fabs(u[i*nx+j] - exact);
        }
    }
    err /= (nx*ny);
    printf("   Avg error = %e\n\n", err);

    memset(u, 0, nx*ny*sizeof(double));

    printf("2. Gauss-Seidel (50 iterations)...\n");
    pde_poisson_2d(nx, ny, dx, dy, f, u, PDE_Dirichlet, 50, 1e-6, "gs");
    res = pde_residual_2d(u, f, nx, ny, dx, dy);
    printf("   Residual = %e\n", res);
    err = 0;
    for (int i = 0; i < ny; i++)
        for (int j = 0; j < nx; j++)
            err += fabs(u[i*nx+j] - sin(M_PI*j*dx)*sin(M_PI*i*dy));
    err /= (nx*ny);
    printf("   Avg error = %e\n\n", err);

    memset(u, 0, nx*ny*sizeof(double));

    printf("3. SOR (omega=1.7, 50 iterations)...\n");
    pde_poisson_2d(nx, ny, dx, dy, f, u, PDE_Dirichlet, 50, 1e-6, "sor");
    res = pde_residual_2d(u, f, nx, ny, dx, dy);
    printf("   Residual = %e\n", res);
    err = 0;
    for (int i = 0; i < ny; i++)
        for (int j = 0; j < nx; j++)
            err += fabs(u[i*nx+j] - sin(M_PI*j*dx)*sin(M_PI*i*dy));
    err /= (nx*ny);
    printf("   Avg error = %e\n\n", err);

    printf("4. Laplacian stencil verification (5-point 2D):\n");
    double test_u[9] = {1,2,1, 2,4,2, 1,2,1};
    double test_lu[9];
    pde_laplacian_5pt_2d(test_u, test_lu, 3, 3, 1.0, 1.0);
    printf("   Center Laplacian = %f (expected 0)\n\n", test_lu[4]);

    free(f); free(u);
    return 0;
}
