#ifndef PDE_SOLVER_H
#define PDE_SOLVER_H

#define PDE_MAX_GRID 512

typedef enum { PDE_Dirichlet, PDE_Neumann, PDE_Periodic } PDEBoundary;

void pde_poisson_2d(int nx, int ny, double dx, double dy,
                    double* f, double* u,
                    PDEBoundary bc_type,
                    int max_iter, double tol,
                    const char* method);

void pde_poisson_3d(int nx, int ny, int nz,
                    double dx, double dy, double dz,
                    double* f, double* u,
                    PDEBoundary bc_type,
                    int max_iter, double tol,
                    const char* method);

void pde_laplacian_5pt_2d(double* u, double* lu, int nx, int ny,
                          double dx, double dy);

void pde_laplacian_7pt_3d(double* u, double* lu, int nx, int ny, int nz,
                          double dx, double dy, double dz);

int  jacobi_iteration_2d(double* u_new, double* u_old, double* f,
                         int nx, int ny, double dx, double dy,
                         PDEBoundary bc_type);

void gauss_seidel_2d(double* u, double* f, int nx, int ny,
                     double dx, double dy, PDEBoundary bc_type);

void sor_2d(double* u, double* f, int nx, int ny,
            double dx, double dy, double omega, PDEBoundary bc_type);

void mg_vcycle_2d(double* u, double* f, int n, double dx, double dy,
                  int levels, int nu1, int nu2, PDEBoundary bc_type);

void apply_dirichlet_2d(double* u, int nx, int ny, double boundary_val);
void apply_neumann_2d  (double* u, int nx, int ny, double dx, double dy,
                         double boundary_flux);
void apply_periodic_2d (double* u, int nx, int ny);

double pde_residual_2d(double* u, double* f, int nx, int ny,
                       double dx, double dy);

/* L6: 1D Heat equation (explicit FTCS + implicit Crank-Nicolson) */
void heat_1d_explicit(double* u, int nx, double dx, double alpha,
                       double dt, int n_steps);
void heat_1d_crank_nicolson(double* u, int nx, double dx, double alpha,
                              double dt, int n_steps);

/* L6: 1D Wave equation (explicit centered difference) */
void wave_1d_explicit(double* u, double* u_prev, int nx, double dx,
                       double c, double dt, int n_steps);

/* L5: ADI method for 2D diffusion (Peaceman-Rachford) */
void adi_2d_diffusion(double* u, int nx, int ny, double dx, double dy,
                       double alpha, double dt, int n_steps);

#endif
