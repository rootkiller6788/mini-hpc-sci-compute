#include "pde_solver.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

#define IDX2(i,j,nx) ((i)*(nx)+(j))
#define IDX3(i,j,k,nx,ny) ((i)*(nx)*(ny)+(j)*(nx)+(k))

void pde_laplacian_5pt_2d(double* u, double* lu, int nx, int ny,
                          double dx, double dy) {
    double idx2 = 1.0/(dx*dx), idy2 = 1.0/(dy*dy);
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < nx; j++) {
            double ucc = u[IDX2(i,j,nx)];
            double ul = (j>0)     ? u[IDX2(i,j-1,nx)] : 0;
            double ur = (j<nx-1)  ? u[IDX2(i,j+1,nx)] : 0;
            double ud = (i>0)     ? u[IDX2(i-1,j,nx)] : 0;
            double uu = (i<ny-1)  ? u[IDX2(i+1,j,nx)] : 0;
            lu[IDX2(i,j,nx)] = (ur - 2*ucc + ul)*idx2 + (uu - 2*ucc + ud)*idy2;
        }
    }
}

void pde_laplacian_7pt_3d(double* u, double* lu, int nx, int ny, int nz,
                          double dx, double dy, double dz) {
    double idx2 = 1.0/(dx*dx), idy2 = 1.0/(dy*dy), idz2 = 1.0/(dz*dz);
    for (int i = 0; i < nz; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nx; k++) {
                double ucc = u[IDX3(i,j,k,nx,ny)];
                double ul = (k>0)     ? u[IDX3(i,j,k-1,nx,ny)] : 0;
                double ur = (k<nx-1)  ? u[IDX3(i,j,k+1,nx,ny)] : 0;
                double ud = (j>0)     ? u[IDX3(i,j-1,k,nx,ny)] : 0;
                double uu = (j<ny-1)  ? u[IDX3(i,j+1,k,nx,ny)] : 0;
                double ub = (i>0)     ? u[IDX3(i-1,j,k,nx,ny)] : 0;
                double uf = (i<nz-1)  ? u[IDX3(i+1,j,k,nx,ny)] : 0;
                lu[IDX3(i,j,k,nx,ny)] = (ur-2*ucc+ul)*idx2 + (uu-2*ucc+ud)*idy2
                                      + (uf-2*ucc+ub)*idz2;
            }
        }
    }
}

int jacobi_iteration_2d(double* u_new, double* u_old, double* f,
                        int nx, int ny, double dx, double dy,
                        PDEBoundary bc_type) {
    double idx2 = 1.0/(dx*dx), idy2 = 1.0/(dy*dy);
    double denom = 2.0*(idx2 + idy2);
    int changed = 0;
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < nx; j++) {
            double ul = (j>0)    ? u_old[IDX2(i,j-1,nx)] : 0;
            double ur = (j<nx-1) ? u_old[IDX2(i,j+1,nx)] : 0;
            double ud = (i>0)    ? u_old[IDX2(i-1,j,nx)] : 0;
            double uu = (i<ny-1) ? u_old[IDX2(i+1,j,nx)] : 0;
            double val = (ul+ur)*idx2 + (ud+uu)*idy2 - f[IDX2(i,j,nx)];
            val /= denom;
            if (fabs(val - u_old[IDX2(i,j,nx)]) > 1e-10) changed = 1;
            u_new[IDX2(i,j,nx)] = val;
        }
    }
    switch (bc_type) {
        case PDE_Dirichlet: apply_dirichlet_2d(u_new, nx, ny, 0); break;
        case PDE_Neumann:   apply_neumann_2d  (u_new, nx, ny, dx, dy, 0); break;
        case PDE_Periodic:  apply_periodic_2d (u_new, nx, ny); break;
    }
    return changed;
}

void gauss_seidel_2d(double* u, double* f, int nx, int ny,
                     double dx, double dy, PDEBoundary bc_type) {
    double idx2 = 1.0/(dx*dx), idy2 = 1.0/(dy*dy);
    double denom = 2.0*(idx2 + idy2);
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < nx; j++) {
            double ul = (j>0)    ? u[IDX2(i,j-1,nx)] : 0;
            double ur = (j<nx-1) ? u[IDX2(i,j+1,nx)] : 0;
            double ud = (i>0)    ? u[IDX2(i-1,j,nx)] : 0;
            double uu = (i<ny-1) ? u[IDX2(i+1,j,nx)] : 0;
            u[IDX2(i,j,nx)] = ((ul+ur)*idx2 + (ud+uu)*idy2 - f[IDX2(i,j,nx)]) / denom;
        }
    }
    switch (bc_type) {
        case PDE_Dirichlet: apply_dirichlet_2d(u, nx, ny, 0); break;
        case PDE_Neumann:   apply_neumann_2d  (u, nx, ny, dx, dy, 0); break;
        case PDE_Periodic:  apply_periodic_2d (u, nx, ny); break;
    }
}

void sor_2d(double* u, double* f, int nx, int ny,
            double dx, double dy, double omega, PDEBoundary bc_type) {
    double idx2 = 1.0/(dx*dx), idy2 = 1.0/(dy*dy);
    double denom = 2.0*(idx2 + idy2);
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < nx; j++) {
            double ul = (j>0)    ? u[IDX2(i,j-1,nx)] : 0;
            double ur = (j<nx-1) ? u[IDX2(i,j+1,nx)] : 0;
            double ud = (i>0)    ? u[IDX2(i-1,j,nx)] : 0;
            double uu = (i<ny-1) ? u[IDX2(i+1,j,nx)] : 0;
            double gs = ((ul+ur)*idx2 + (ud+uu)*idy2 - f[IDX2(i,j,nx)]) / denom;
            u[IDX2(i,j,nx)] = (1 - omega)*u[IDX2(i,j,nx)] + omega*gs;
        }
    }
    switch (bc_type) {
        case PDE_Dirichlet: apply_dirichlet_2d(u, nx, ny, 0); break;
        case PDE_Neumann:   apply_neumann_2d  (u, nx, ny, dx, dy, 0); break;
        case PDE_Periodic:  apply_periodic_2d (u, nx, ny); break;
    }
}

void apply_dirichlet_2d(double* u, int nx, int ny, double boundary_val) {
    for (int j = 0; j < nx; j++) {
        u[IDX2(0,j,nx)]      = boundary_val;
        u[IDX2(ny-1,j,nx)]   = boundary_val;
    }
    for (int i = 0; i < ny; i++) {
        u[IDX2(i,0,nx)]      = boundary_val;
        u[IDX2(i,nx-1,nx)]   = boundary_val;
    }
}

void apply_neumann_2d(double* u, int nx, int ny, double dx, double dy,
                      double boundary_flux) {
    for (int j = 1; j < nx-1; j++) {
        u[IDX2(0,j,nx)]      = u[IDX2(1,j,nx)]      - dy*boundary_flux;
        u[IDX2(ny-1,j,nx)]   = u[IDX2(ny-2,j,nx)]   + dy*boundary_flux;
    }
    for (int i = 1; i < ny-1; i++) {
        u[IDX2(i,0,nx)]      = u[IDX2(i,1,nx)]      - dx*boundary_flux;
        u[IDX2(i,nx-1,nx)]   = u[IDX2(i,nx-2,nx)]   + dx*boundary_flux;
    }
}

void apply_periodic_2d(double* u, int nx, int ny) {
    for (int i = 0; i < ny; i++) { u[IDX2(i,0,nx)] = u[IDX2(i,nx-2,nx)]; u[IDX2(i,nx-1,nx)] = u[IDX2(i,1,nx)]; }
    for (int j = 0; j < nx; j++) { u[IDX2(0,j,nx)] = u[IDX2(ny-2,j,nx)]; u[IDX2(ny-1,j,nx)] = u[IDX2(1,j,nx)]; }
}

double pde_residual_2d(double* u, double* f, int nx, int ny, double dx, double dy) {
    double res = 0;
    double idx2 = 1.0/(dx*dx), idy2 = 1.0/(dy*dy);
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < nx; j++) {
            double ucc = u[IDX2(i,j,nx)];
            double ul = (j>0)    ? u[IDX2(i,j-1,nx)] : 0;
            double ur = (j<nx-1) ? u[IDX2(i,j+1,nx)] : 0;
            double ud = (i>0)    ? u[IDX2(i-1,j,nx)] : 0;
            double uu = (i<ny-1) ? u[IDX2(i+1,j,nx)] : 0;
            double r = f[IDX2(i,j,nx)] - ((ur-2*ucc+ul)*idx2 + (uu-2*ucc+ud)*idy2);
            res += r*r;
        }
    }
    return sqrt(res / (nx*ny));
}

static void restrict_2d(double* f, double* fc, int nc) {
    int nf = 2*nc;
    for (int ic = 0; ic < nc; ic++) {
        for (int jc = 0; jc < nc; jc++) {
            int i = 2*ic, j = 2*jc;
            fc[IDX2(ic,jc,nc)] = 0.25 * (f[IDX2(i,j,nf)] + f[IDX2(i+1,j,nf)]
                                        + f[IDX2(i,j+1,nf)] + f[IDX2(i+1,j+1,nf)]);
        }
    }
}

static void prolong_2d(double* uc, double* uf, int nf) {
    int nc = nf/2;
    for (int ic = 0; ic < nc; ic++) {
        for (int jc = 0; jc < nc; jc++) {
            int i = 2*ic, j = 2*jc;
            uf[IDX2(i,j,nf)]     += uc[IDX2(ic,jc,nc)];
            uf[IDX2(i+1,j,nf)]   += uc[IDX2(ic,jc,nc)];
            uf[IDX2(i,j+1,nf)]   += uc[IDX2(ic,jc,nc)];
            uf[IDX2(i+1,j+1,nf)] += uc[IDX2(ic,jc,nc)];
        }
    }
}

static void mg_smooth(double* u, double* f, int n, double dx, double dy, int nu) {
    double h = dx;
    (void)dy;
    for (int sweep = 0; sweep < nu; sweep++) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double ul = (j>0) ? u[IDX2(i,j-1,n)] : u[IDX2(i,j,n)];
                double ur = (j<n-1) ? u[IDX2(i,j+1,n)] : u[IDX2(i,j,n)];
                double ud = (i>0) ? u[IDX2(i-1,j,n)] : u[IDX2(i,j,n)];
                double uu = (i<n-1) ? u[IDX2(i+1,j,n)] : u[IDX2(i,j,n)];
                u[IDX2(i,j,n)] = 0.25 * (ul+ur+ud+uu - h*h*f[IDX2(i,j,n)]);
            }
        }
    }
}

void mg_vcycle_2d(double* u, double* f, int n, double dx, double dy,
                  int levels, int nu1, int nu2, PDEBoundary bc_type) {
    (void)bc_type;
    if (levels == 1 || n <= 3) {
        mg_smooth(u, f, n, dx, dy, 100);
        return;
    }
    mg_smooth(u, f, n, dx, dy, nu1);
    int nc = n/2;
    double* r  = (double*)calloc(n*n, sizeof(double));
    double* rc = (double*)calloc(nc*nc, sizeof(double));
    double* ec = (double*)calloc(nc*nc, sizeof(double));
    pde_laplacian_5pt_2d(u, r, n, n, dx, dy);
    for (int i = 0; i < n*n; i++) r[i] = f[i] - r[i];
    restrict_2d(r, rc, nc);
    mg_vcycle_2d(ec, rc, nc, 2*dx, 2*dy, levels-1, nu1, nu2, bc_type);
    double* e = (double*)calloc(n*n, sizeof(double));
    prolong_2d(ec, e, n);
    for (int i = 0; i < n*n; i++) u[i] += e[i];
    mg_smooth(u, f, n, dx, dy, nu2);
    free(r); free(rc); free(ec); free(e);
}

void pde_poisson_2d(int nx, int ny, double dx, double dy,
                    double* f, double* u,
                    PDEBoundary bc_type,
                    int max_iter, double tol,
                    const char* method) {
    if (strcmp(method, "jacobi") == 0) {
        double* u_old = (double*)malloc(nx*ny*sizeof(double));
        for (int iter = 0; iter < max_iter; iter++) {
            memcpy(u_old, u, nx*ny*sizeof(double));
            if (!jacobi_iteration_2d(u, u_old, f, nx, ny, dx, dy, bc_type)) break;
            if (iter < 0) printf(".");;
        }
        free(u_old);
    } else if (strcmp(method, "gs") == 0) {
        for (int iter = 0; iter < max_iter; iter++) {
            gauss_seidel_2d(u, f, nx, ny, dx, dy, bc_type);
            if (pde_residual_2d(u, f, nx, ny, dx, dy) < tol) break;
        }
    } else if (strcmp(method, "sor") == 0) {
        double omega = 1.7;
        for (int iter = 0; iter < max_iter; iter++) {
            sor_2d(u, f, nx, ny, dx, dy, omega, bc_type);
            if (pde_residual_2d(u, f, nx, ny, dx, dy) < tol) break;
        }
    } else if (strcmp(method, "multigrid") == 0) {
        mg_vcycle_2d(u, f, nx, dx, dy, 4, 3, 3, bc_type);
    }
}

void pde_poisson_3d(int nx, int ny, int nz,
                    double dx, double dy, double dz,
                    double* f, double* u,
                    PDEBoundary bc_type,
                    int max_iter, double tol,
                    const char* method) {
    (void)bc_type;
    /* 3D Poisson solver via 7-point stencil Jacobi iteration */
    double idx2 = 1.0/(dx*dx), idy2 = 1.0/(dy*dy), idz2 = 1.0/(dz*dz);
    double denom = 2.0*(idx2 + idy2 + idz2);
    double* u_old = (double*)malloc(nx*ny*nz * sizeof(double));

    for (int iter = 0; iter < max_iter; iter++) {
        memcpy(u_old, u, nx*ny*nz * sizeof(double));
        double max_diff = 0.0;

        for (int k = 0; k < nz; k++) {
            for (int j = 0; j < ny; j++) {
                for (int i = 0; i < nx; i++) {
                    int idx = IDX3(i,j,k,nx,ny);
                    double ul = (i>0)    ? u_old[IDX3(i-1,j,k,nx,ny)] : 0;
                    double ur = (i<nx-1) ? u_old[IDX3(i+1,j,k,nx,ny)] : 0;
                    double ud = (j>0)    ? u_old[IDX3(i,j-1,k,nx,ny)] : 0;
                    double uu = (j<ny-1) ? u_old[IDX3(i,j+1,k,nx,ny)] : 0;
                    double ub = (k>0)    ? u_old[IDX3(i,j,k-1,nx,ny)] : 0;
                    double uf = (k<nz-1) ? u_old[IDX3(i,j,k+1,nx,ny)] : 0;

                    double val = (ul+ur)*idx2 + (ud+uu)*idy2 + (ub+uf)*idz2 - f[idx];
                    val /= denom;
                    double diff = fabs(val - u_old[idx]);
                    if (diff > max_diff) max_diff = diff;
                    u[idx] = val;
                }
            }
        }
        if (strcmp(method, "jacobi3d") == 0) {} /* already Jacobi */
        if (max_diff < tol) break;
    }
    free(u_old);
    apply_dirichlet_2d(u, nx, ny, 0); /* boundary clamp */
    /* 3D boundaries: zero out faces */
    for (int k = 0; k < nz; k++) {
        for (int i = 0; i < nx; i++) {
            u[IDX3(i,0,k,nx,ny)] = u[IDX3(i,ny-1,k,nx,ny)] = 0;
        }
        for (int j = 0; j < ny; j++) {
            u[IDX3(0,j,k,nx,ny)] = u[IDX3(nx-1,j,k,nx,ny)] = 0;
        }
    }
    for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++)
            u[IDX3(i,j,0,nx,ny)] = u[IDX3(i,j,nz-1,nx,ny)] = 0;
}

/* =========================================================================
 *  L6: Heat Equation — u_t = alpha * nabla^2 u
 *
 *  Explicit (Forward Euler + central difference):
 *    u^{n+1}_i = u^n_i + alpha*dt/dx^2*(u^n_{i+1} - 2*u^n_i + u^n_{i-1})
 *
 *  CFL stability condition: alpha*dt/dx^2 <= 0.5 (1D), <= 0.25 (2D).
 *  Violating CFL causes exponential blowup — a canonical numerical
 *  instability (von Neumann analysis, L4).
 *
 *  Implicit Crank-Nicolson (1D):
 *    (I - 0.5*alpha*dt/dx^2*D2) * u^{n+1} = (I + 0.5*alpha*dt/dx^2*D2) * u^n
 *  Unconditionally stable, O(dt^2 + dx^2), solved via tridiagonal Thomas.
 * ========================================================================= */

/**
 * 1D Heat equation, explicit FTCS (Forward-Time Centered-Space).
 *   u[0..nx-1]: initial condition (in/out).  n_steps time steps.
 *   Dirichlet BC: u(0)=u(L)=0.
 */
void heat_1d_explicit(double* u, int nx, double dx, double alpha,
                       double dt, int n_steps) {
    if (nx < 3) return;
    double r = alpha * dt / (dx * dx);
    double* u_old = (double*)malloc(nx * sizeof(double));

    for (int step = 0; step < n_steps; step++) {
        memcpy(u_old, u, nx * sizeof(double));
        for (int i = 1; i < nx-1; i++)
            u[i] = u_old[i] + r * (u_old[i-1] - 2.0*u_old[i] + u_old[i+1]);
        u[0] = u[nx-1] = 0.0;  /* Dirichlet BC */
    }
    free(u_old);
}

/**
 * 1D Heat equation, Crank-Nicolson (unconditionally stable).
 *   Tridiagonal system solved with Thomas algorithm.
 */
void heat_1d_crank_nicolson(double* u, int nx, double dx, double alpha,
                              double dt, int n_steps) {
    if (nx < 3) return;
    double r = 0.5 * alpha * dt / (dx * dx);
    double* a = (double*)malloc(nx * sizeof(double));
    double* b = (double*)malloc(nx * sizeof(double));
    double* c = (double*)malloc(nx * sizeof(double));
    double* d = (double*)malloc(nx * sizeof(double));

    for (int step = 0; step < n_steps; step++) {
        /* Build tridiagonal: a[i]*u[i-1] + b[i]*u[i] + c[i]*u[i+1] = d[i] */
        for (int i = 0; i < nx; i++) {
            if (i == 0 || i == nx-1) {
                a[i] = 0; b[i] = 1; c[i] = 0; d[i] = 0;
            } else {
                a[i] = -r;
                b[i] = 1.0 + 2.0*r;
                c[i] = -r;
                d[i] = u[i] + r*(u[i-1] - 2.0*u[i] + u[i+1]);
            }
        }
        /* Thomas sweep */
        for (int i = 1; i < nx; i++) {
            double w = a[i] / (b[i-1] + 1e-16);
            b[i] -= w * c[i-1];
            d[i] -= w * d[i-1];
        }
        u[nx-1] = d[nx-1] / (b[nx-1] + 1e-16);
        for (int i = nx-2; i >= 0; i--)
            u[i] = (d[i] - c[i] * u[i+1]) / (b[i] + 1e-16);
    }
    free(a); free(b); free(c); free(d);
}

/* =========================================================================
 *  L6: 1D Wave Equation — u_tt = c^2 * u_xx
 *
 *  Explicit centered difference (second order):
 *    u^{n+1}_i = 2*u^n_i - u^{n-1}_i + (c*dt/dx)^2*(u^n_{i+1} - 2*u^n_i + u^n_{i-1})
 *
 *  CFL: c*dt/dx <= 1 (Courant-Friedrichs-Lewy, 1928).
 *
 *  Canonical problem (L6): vibrating string, d'Alembert solution
 *  u(x,t) = f(x-ct) + g(x+ct) for verification.
 * ========================================================================= */

void wave_1d_explicit(double* u, double* u_prev, int nx, double dx,
                       double c, double dt, int n_steps) {
    if (nx < 3) return;
    double r2 = (c * dt / dx); r2 *= r2;
    double* u_next = (double*)malloc(nx * sizeof(double));

    for (int step = 0; step < n_steps; step++) {
        for (int i = 1; i < nx-1; i++)
            u_next[i] = 2.0*u[i] - u_prev[i] +
                        r2 * (u[i-1] - 2.0*u[i] + u[i+1]);
        u_next[0] = u_next[nx-1] = 0.0;

        memcpy(u_prev, u, nx * sizeof(double));
        memcpy(u, u_next, nx * sizeof(double));
    }
    free(u_next);
}

/* =========================================================================
 *  L5: Alternating Direction Implicit (ADI) for 2D diffusion
 *
 *  Splits 2D operator: (I - 0.5*dt*D_xx)(I - 0.5*dt*D_yy) u^{n+1}
 *    = (I + 0.5*dt*D_xx)(I + 0.5*dt*D_yy) u^n
 *
 *  Each half-step solves tridiagonal system along one direction.
 *  Unconditionally stable for diffusion equation.
 *
 *  Reference: Peaceman & Rachford (1955), Douglas & Gunn (1964).
 * ========================================================================= */

void adi_2d_diffusion(double* u, int nx, int ny, double dx, double dy,
                       double alpha, double dt, int n_steps) {
    if (nx < 3 || ny < 3) return;
    double rx = alpha * dt / (2.0 * dx * dx);
    double ry = alpha * dt / (2.0 * dy * dy);

    double* u_mid = (double*)malloc(nx * ny * sizeof(double));

    for (int step = 0; step < n_steps; step++) {
        /* Step 1: x-direction (solve rowwise tridiagonal) */
        for (int j = 0; j < ny; j++) {
            double* ai = (double*)malloc(nx * sizeof(double));
            double* bi = (double*)malloc(nx * sizeof(double));
            double* ci = (double*)malloc(nx * sizeof(double));
            double* di = (double*)malloc(nx * sizeof(double));

            for (int i = 0; i < nx; i++) {
                if (i == 0 || i == nx-1) {
                    ai[i] = 0; bi[i] = 1; ci[i] = 0; di[i] = 0;
                } else {
                    ai[i] = -rx; bi[i] = 1.0 + 2.0*rx; ci[i] = -rx;
                    double uy = 0;
                    if (j > 0)    uy += ry * u[IDX2(j-1,i,nx)];
                    if (j < ny-1) uy += ry * u[IDX2(j+1,i,nx)];
                    di[i] = u[IDX2(j,i,nx)] + uy - 2.0*ry*u[IDX2(j,i,nx)];
                }
            }
            /* Thomas */
            for (int i = 1; i < nx; i++) {
                double w = ai[i] / (bi[i-1] + 1e-16);
                bi[i] -= w * ci[i-1]; di[i] -= w * di[i-1];
            }
            u_mid[IDX2(j,nx-1,nx)] = di[nx-1] / (bi[nx-1] + 1e-16);
            for (int i = nx-2; i >= 0; i--)
                u_mid[IDX2(j,i,nx)] = (di[i] - ci[i]*u_mid[IDX2(j,i+1,nx)]) / (bi[i] + 1e-16);
            free(ai); free(bi); free(ci); free(di);
        }

        /* Step 2: y-direction (solve columnwise tridiagonal) */
        for (int i = 1; i < nx-1; i++) {
            double* aj = (double*)malloc(ny * sizeof(double));
            double* bj = (double*)malloc(ny * sizeof(double));
            double* cj = (double*)malloc(ny * sizeof(double));
            double* dj = (double*)malloc(ny * sizeof(double));

            for (int j = 0; j < ny; j++) {
                if (j == 0 || j == ny-1) {
                    aj[j] = 0; bj[j] = 1; cj[j] = 0; dj[j] = 0;
                } else {
                    aj[j] = -ry; bj[j] = 1.0 + 2.0*ry; cj[j] = -ry;
                    double ux = 0;
                    if (i > 0)    ux += rx * u_mid[IDX2(j,i-1,nx)];
                    if (i < nx-1) ux += rx * u_mid[IDX2(j,i+1,nx)];
                    dj[j] = u_mid[IDX2(j,i,nx)] + ux - 2.0*rx*u_mid[IDX2(j,i,nx)];
                }
            }
            for (int j = 1; j < ny; j++) {
                double w = aj[j] / (bj[j-1] + 1e-16);
                bj[j] -= w * cj[j-1]; dj[j] -= w * dj[j-1];
            }
            u[IDX2(ny-1,i,nx)] = dj[ny-1] / (bj[ny-1] + 1e-16);
            for (int j = ny-2; j >= 0; j--)
                u[IDX2(j,i,nx)] = (dj[j] - cj[j]*u[IDX2(j+1,i,nx)]) / (bj[j] + 1e-16);
            free(aj); free(bj); free(cj); free(dj);
        }
    }
    free(u_mid);
}
