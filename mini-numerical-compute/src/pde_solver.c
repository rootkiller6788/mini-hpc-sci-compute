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
    (void)nx; (void)ny; (void)nz; (void)dx; (void)dy; (void)dz;
    (void)f; (void)u; (void)bc_type; (void)max_iter; (void)tol;
    (void)method;
}
