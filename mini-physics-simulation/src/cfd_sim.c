#include "cfd_sim.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static const int ex[9] = {0, 1, 0, -1,  0, 1, -1, -1,  1};
static const int ey[9] = {0, 0, 1,  0, -1, 1,  1, -1, -1};
static const double w[9] = {4.0/9.0,
    1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0};

double lbm_eq(int k, double rho, double ux, double uy) {
    double cu = (double)ex[k] * ux + (double)ey[k] * uy;
    double u2 = ux * ux + uy * uy;
    double cs2 = 1.0 / 3.0;
    double cs4 = cs2 * cs2;
    return w[k] * rho * (1.0 + cu / cs2 + (cu * cu) / (2.0 * cs4) - u2 / (2.0 * cs2));
}

void lbm_init(LBMGrid *g, int nx, int ny, double tau, double dx, double dt) {
    g->nx = nx; g->ny = ny; g->tau = tau; g->omega = 1.0 / tau;
    g->dx = dx; g->dt = dt; g->turbulence = LBM_TURB_NONE;
    size_t sz = (size_t)nx * ny;
    for (int k = 0; k < 9; k++) {
        g->f[k] = (double *)calloc(sz, sizeof(double));
        g->f_new[k] = (double *)calloc(sz, sizeof(double));
    }
    g->rho = (double *)calloc(sz, sizeof(double));
    g->ux = (double *)calloc(sz, sizeof(double));
    g->uy = (double *)calloc(sz, sizeof(double));
    for (int i = 0; i < 4; i++) g->bc_type[i] = LBM_BC_BOUNCE_BACK;
}

void lbm_free(LBMGrid *g) {
    for (int k = 0; k < 9; k++) { free(g->f[k]); free(g->f_new[k]); }
    free(g->rho); free(g->ux); free(g->uy);
}

void lbm_set_bc(LBMGrid *g, int side, int type) {
    if (side >= 0 && side < 4) g->bc_type[side] = type;
}

void lbm_set_velocity_bc(LBMGrid *g, int side, double ux, double uy) {
    (void)g; (void)side; (void)ux; (void)uy;
}

void lbm_init_equilibrium(LBMGrid *g, double rho0, double ux0, double uy0) {
    for (int j = 0; j < g->ny; j++) {
        for (int i = 0; i < g->nx; i++) {
            size_t idx = (size_t)j * g->nx + i;
            for (int k = 0; k < 9; k++) {
                g->f[k][idx] = lbm_eq(k, rho0, ux0, uy0);
            }
            g->rho[idx] = rho0; g->ux[idx] = ux0; g->uy[idx] = uy0;
        }
    }
}

void lbm_collide_bgk(LBMGrid *g) {
    double omega = g->omega;
    for (int j = 0; j < g->ny; j++) {
        for (int i = 0; i < g->nx; i++) {
            size_t idx = (size_t)j * g->nx + i;
            double r = g->rho[idx], u = g->ux[idx], v = g->uy[idx];
            for (int k = 0; k < 9; k++) {
                double feq = lbm_eq(k, r, u, v);
                g->f[k][idx] = (1.0 - omega) * g->f[k][idx] + omega * feq;
            }
        }
    }
}

double lbm_smagorinsky_tau(LBMGrid *g) {
    double tau0 = g->tau;
    double C_s = 0.18;
    double Q = 0.0;

    for (int j = 0; j < g->ny; j++) {
        for (int i = 0; i < g->nx; i++) {
            size_t idx = (size_t)j * g->nx + i;
            double Qxx = 0.0, Qxy = 0.0, Qyy = 0.0;
            for (int k = 0; k < 9; k++) {
                double fneq = g->f[k][idx] - lbm_eq(k, g->rho[idx], g->ux[idx], g->uy[idx]);
                Qxx += (double)(ex[k] * ex[k]) * fneq;
                Qxy += (double)(ex[k] * ey[k]) * fneq;
                Qyy += (double)(ey[k] * ey[k]) * fneq;
            }
            double S = sqrt(2.0 * (Qxx * Qxx + 2.0 * Qxy * Qxy + Qyy * Qyy));
            Q += S;
        }
    }
    Q /= (double)(g->nx * g->ny);
    double tau_sgs = 0.5 * (sqrt(tau0 * tau0 + 18.0 * C_s * C_s * Q) - tau0);
    return tau0 + tau_sgs;
}

void lbm_collide_smagorinsky(LBMGrid *g, double Cs) {
    (void)Cs;
    double tau_eff = lbm_smagorinsky_tau(g);
    double omega = 1.0 / tau_eff;
    for (int j = 0; j < g->ny; j++) {
        for (int i = 0; i < g->nx; i++) {
            size_t idx = (size_t)j * g->nx + i;
            double r = g->rho[idx], u = g->ux[idx], v = g->uy[idx];
            for (int k = 0; k < 9; k++) {
                double feq = lbm_eq(k, r, u, v);
                g->f[k][idx] = (1.0 - omega) * g->f[k][idx] + omega * feq;
            }
        }
    }
}

void lbm_stream(LBMGrid *g) {
    for (int k = 0; k < 9; k++) {
        memset(g->f_new[k], 0, (size_t)g->nx * g->ny * sizeof(double));
    }
    for (int j = 0; j < g->ny; j++) {
        for (int i = 0; i < g->nx; i++) {
            size_t idx = (size_t)j * g->nx + i;
            for (int k = 0; k < 9; k++) {
                int ni = i + ex[k];
                int nj = j + ey[k];
                if (ni >= 0 && ni < g->nx && nj >= 0 && nj < g->ny) {
                    g->f_new[k][(size_t)nj * g->nx + ni] = g->f[k][idx];
                }
            }
        }
    }
    for (int k = 0; k < 9; k++) {
        double *tmp = g->f[k]; g->f[k] = g->f_new[k]; g->f_new[k] = tmp;
    }
}

void lbm_apply_bc(LBMGrid *g) {
    for (int i = 0; i < g->nx; i++) {
        if (g->bc_type[0] == LBM_BC_BOUNCE_BACK) {
            g->f[2][i] = g->f[4][i];
            g->f[5][i] = g->f[7][i];
            g->f[6][i] = g->f[8][i];
        }
        if (g->bc_type[1] == LBM_BC_BOUNCE_BACK) {
            size_t bidx = (size_t)(g->ny - 1) * g->nx + i;
            g->f[4][bidx] = g->f[2][bidx];
            g->f[7][bidx] = g->f[5][bidx];
            g->f[8][bidx] = g->f[6][bidx];
        }
    }
    for (int j = 0; j < g->ny; j++) {
        if (g->bc_type[2] == LBM_BC_PERIODIC) {
            for (int k : {1, 5, 8}) {
                size_t left = (size_t)j * g->nx;
                size_t right = (size_t)j * g->nx + g->nx - 1;
                double tmp = g->f[k][left];
                g->f[k][left] = g->f[k][right];
                g->f[k][right] = tmp;
            }
        }
    }
}

void lbm_macro(LBMGrid *g) {
    for (int j = 0; j < g->ny; j++) {
        for (int i = 0; i < g->nx; i++) {
            size_t idx = (size_t)j * g->nx + i;
            double r = 0.0, u = 0.0, v = 0.0;
            for (int k = 0; k < 9; k++) {
                r += g->f[k][idx];
                u += (double)ex[k] * g->f[k][idx];
                v += (double)ey[k] * g->f[k][idx];
            }
            g->rho[idx] = r;
            g->ux[idx] = (r > 1e-12) ? u / r : 0.0;
            g->uy[idx] = (r > 1e-12) ? v / r : 0.0;
        }
    }
}

void lbm_step(LBMGrid *g) {
    lbm_collide_bgk(g);
    lbm_stream(g);
    lbm_apply_bc(g);
    lbm_macro(g);
}

void lbm_add_cylinder(LBMGrid *g, Cylinder cyl) {
    for (int j = 0; j < g->ny; j++) {
        for (int i = 0; i < g->nx; i++) {
            double dx = (double)i - cyl.cx;
            double dy = (double)j - cyl.cy;
            if (dx * dx + dy * dy < 25.0) {
                size_t idx = (size_t)j * g->nx + i;
                g->rho[idx] = 1.0;
                g->ux[idx] = 0.0;
                g->uy[idx] = 0.0;
            }
        }
    }
}

void lbm_bounce_back_obstacle(LBMGrid *g, int *obstacle) {
    for (int j = 0; j < g->ny; j++) {
        for (int i = 0; i < g->nx; i++) {
            size_t idx = (size_t)j * g->nx + i;
            if (obstacle[idx]) {
                double tmp1 = g->f[1][idx]; g->f[1][idx] = g->f[3][idx]; g->f[3][idx] = tmp1;
                double tmp2 = g->f[2][idx]; g->f[2][idx] = g->f[4][idx]; g->f[4][idx] = tmp2;
                double tmp3 = g->f[5][idx]; g->f[5][idx] = g->f[7][idx]; g->f[7][idx] = tmp3;
                double tmp4 = g->f[6][idx]; g->f[6][idx] = g->f[8][idx]; g->f[8][idx] = tmp4;
            }
        }
    }
}

double lbm_reynolds(double u_char, double L_char, double nu) {
    return u_char * L_char / nu;
}

void lbm_set_tau_from_Re(LBMGrid *g, double Re, double u_char, double L_char) {
    double nu = u_char * L_char / Re;
    double cs2 = 1.0 / 3.0;
    g->tau = 3.0 * nu / (cs2 * g->dx * g->dx / g->dt) + 0.5;
    g->omega = 1.0 / g->tau;
}

void lbm_output_vtk(const LBMGrid *g, const char *fname, int step) {
    char buf[256];
    sprintf_s(buf, sizeof(buf), "%s_%06d.vtk", fname, step);
    FILE *fp = NULL;
    fopen_s(&fp, buf, "w");
    if (!fp) return;

    fprintf(fp, "# vtk DataFile Version 3.0\n");
    fprintf(fp, "LBM output step %d\n", step);
    fprintf(fp, "ASCII\n");
    fprintf(fp, "DATASET STRUCTURED_POINTS\n");
    fprintf(fp, "DIMENSIONS %d %d 1\n", g->nx, g->ny);
    fprintf(fp, "ORIGIN 0 0 0\n");
    fprintf(fp, "SPACING 1 1 1\n");
    fprintf(fp, "POINT_DATA %d\n", g->nx * g->ny);
    fprintf(fp, "SCALARS velocity float 1\n");
    fprintf(fp, "LOOKUP_TABLE default\n");
    for (int j = 0; j < g->ny; j++) {
        for (int i = 0; i < g->nx; i++) {
            size_t idx = (size_t)j * g->nx + i;
            double vel = sqrt(g->ux[idx] * g->ux[idx] + g->uy[idx] * g->uy[idx]);
            fprintf(fp, "%f\n", vel);
        }
    }
    fclose(fp);
}
