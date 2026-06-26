#include "sph_method.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define M_PI 3.14159265358979323846

double sph_cubic_spline(double r, double h) {
    double q = r / h;
    double a = 1.0 / (M_PI * h * h * h);
    if (q < 0.0) return 0.0;
    if (q <= 1.0) return a * (1.0 - 1.5 * q * q + 0.75 * q * q * q);
    if (q <= 2.0) return a * 0.25 * (2.0 - q) * (2.0 - q) * (2.0 - q);
    return 0.0;
}

double sph_cubic_grad(double r, double h) {
    double q = r / h;
    double a = 1.0 / (M_PI * h * h * h * h);
    if (q < 0.0) return 0.0;
    if (q <= 1.0) return a * (-3.0 * q + 2.25 * q * q);
    if (q <= 2.0) return a * (-0.75 * (2.0 - q) * (2.0 - q));
    return 0.0;
}

double sph_wendland(double r, double h) {
    double q = r / h;
    if (q >= 2.0) return 0.0;
    double a = 21.0 / (16.0 * M_PI * h * h * h);
    return a * (1.0 - 0.5 * q) * (1.0 - 0.5 * q) * (1.0 - 0.5 * q) * (1.0 - 0.5 * q) * (2.0 * q + 1.0);
}

double sph_wendland_grad(double r, double h) {
    double q = r / h;
    if (q >= 2.0) return 0.0;
    double a = 21.0 / (16.0 * M_PI * h * h * h * h);
    return a * (-5.0 * q) * (1.0 - 0.5 * q) * (1.0 - 0.5 * q) * (1.0 - 0.5 * q);
}

void sph_init(SPHSystem *sys, int max_n, double h, double rho0,
              double k, double gamma, double mu) {
    sys->max_n = max_n;
    sys->n = 0;
    sys->h_sup = h;
    sys->rho0 = rho0;
    sys->mass = rho0 * h * h * h / 8.0;
    sys->k = k;
    sys->gamma = gamma;
    sys->mu = mu;
    sys->cs = sqrt(k * gamma / rho0);

    sys->p = (SPHParticle *)calloc((size_t)max_n, sizeof(SPHParticle));
    sys->density = (double *)calloc((size_t)max_n, sizeof(double));
    sys->pressure = (double *)calloc((size_t)max_n, sizeof(double));
    sys->ax = (double *)calloc((size_t)max_n, sizeof(double));
    sys->ay = (double *)calloc((size_t)max_n, sizeof(double));
    sys->az = (double *)calloc((size_t)max_n, sizeof(double));

    sys->world_min[0] = sys->world_min[1] = sys->world_min[2] = -1e10;
    sys->world_max[0] = sys->world_max[1] = sys->world_max[2] = 1e10;
}

void sph_free(SPHSystem *sys) {
    free(sys->p);
    free(sys->density);
    free(sys->pressure);
    free(sys->ax); free(sys->ay); free(sys->az);
    free(sys->cell_list);
    free(sys->cell_index);
    memset(sys, 0, sizeof(*sys));
}

void sph_add_particle(SPHSystem *sys, double x, double y, double z,
                      double vx, double vy, double vz, int type) {
    if (sys->n >= sys->max_n) return;
    SPHParticle *p = &sys->p[sys->n];
    p->x = x; p->y = y; p->z = z;
    p->vx = vx; p->vy = vy; p->vz = vz;
    p->rho = sys->rho0;
    p->p = 0.0;
    p->m = sys->mass;
    p->h = sys->h_sup;
    p->type = type;
    sys->n++;
}

void sph_build_cell_list(SPHSystem *sys) {
    double h = sys->h_sup * 2.0;
    sys->cell_size = h;
    double xmin = 1e10, xmax = -1e10, ymin = 1e10, ymax = -1e10, zmin = 1e10, zmax = -1e10;
    for (int i = 0; i < sys->n; i++) {
        SPHParticle *p = &sys->p[i];
        if (p->x < xmin) xmin = p->x; if (p->x > xmax) xmax = p->x;
        if (p->y < ymin) ymin = p->y; if (p->y > ymax) ymax = p->y;
        if (p->z < zmin) zmin = p->z; if (p->z > zmax) zmax = p->z;
    }
    sys->world_min[0] = xmin - h; sys->world_min[1] = ymin - h; sys->world_min[2] = zmin - h;
    sys->world_max[0] = xmax + h; sys->world_max[1] = ymax + h; sys->world_max[2] = zmax + h;

    sys->nx = (int)((sys->world_max[0] - sys->world_min[0]) / h) + 1;
    sys->ny = (int)((sys->world_max[1] - sys->world_min[1]) / h) + 1;
    sys->nz = (int)((sys->world_max[2] - sys->world_min[2]) / h) + 1;
    if (sys->nx < 1) sys->nx = 1;
    if (sys->ny < 1) sys->ny = 1;
    if (sys->nz < 1) sys->nz = 1;

    int ncells = sys->nx * sys->ny * sys->nz;
    free(sys->cell_list);
    free(sys->cell_index);
    sys->cell_list = (int *)calloc((size_t)ncells + 1, sizeof(int));
    sys->cell_index = (int *)calloc((size_t)sys->n, sizeof(int));

    for (int i = 0; i < sys->n; i++) {
        SPHParticle *p = &sys->p[i];
        int cx = (int)((p->x - sys->world_min[0]) / h);
        int cy = (int)((p->y - sys->world_min[1]) / h);
        int cz = (int)((p->z - sys->world_min[2]) / h);
        if (cx < 0) cx = 0; if (cx >= sys->nx) cx = sys->nx - 1;
        if (cy < 0) cy = 0; if (cy >= sys->ny) cy = sys->ny - 1;
        if (cz < 0) cz = 0; if (cz >= sys->nz) cz = sys->nz - 1;
        int cell = (cz * sys->ny + cy) * sys->nx + cx;
        sys->cell_index[i] = cell;
        sys->cell_list[cell]++;
    }

    int total = 0;
    for (int c = 0; c < ncells; c++) {
        int cnt = sys->cell_list[c];
        sys->cell_list[c] = total;
        total += cnt;
    }
    sys->cell_list[ncells] = total;
}

void sph_compute_density(SPHSystem *sys) {
    double h = sys->h_sup;
    for (int i = 0; i < sys->n; i++) {
        double rho = 0.0;
        for (int j = 0; j < sys->n; j++) {
            double dx = sys->p[j].x - sys->p[i].x;
            double dy = sys->p[j].y - sys->p[i].y;
            double dz = sys->p[j].z - sys->p[i].z;
            double r = sqrt(dx * dx + dy * dy + dz * dz);
            rho += sys->p[j].m * sph_cubic_spline(r, h);
        }
        sys->p[i].rho = rho;
    }
}

void sph_pressure_eos(SPHSystem *sys, int eos_type) {
    for (int i = 0; i < sys->n; i++) {
        if (eos_type == SPH_EOS_IDEAL_GAS) {
            sys->p[i].p = sys->k * sys->p[i].rho;
        } else {
            double ratio = sys->p[i].rho / sys->rho0;
            sys->p[i].p = sys->k * (pow(ratio, sys->gamma) - 1.0);
        }
    }
}

void sph_compute_forces(SPHSystem *sys) {
    double h = sys->h_sup;
    double rho0 = sys->rho0;
    double cs = sys->cs;

    for (int i = 0; i < sys->n; i++) {
        sys->ax[i] = 0.0; sys->ay[i] = 0.0; sys->az[i] = 0.0;
    }

    for (int i = 0; i < sys->n; i++) {
        if (sys->p[i].type == SPH_BOUNDARY) continue;
        for (int j = 0; j < sys->n; j++) {
            if (i == j) continue;
            double dx = sys->p[j].x - sys->p[i].x;
            double dy = sys->p[j].y - sys->p[i].y;
            double dz = sys->p[j].z - sys->p[i].z;
            double r = sqrt(dx * dx + dy * dy + dz * dz);
            double r_grad = sph_cubic_grad(r, h);
            if (fabs(r_grad) < 1e-15) continue;

            double rho_i = sys->p[i].rho, rho_j = sys->p[j].rho;
            double p_i = sys->p[i].p, p_j = sys->p[j].p;
            double p_term = (p_i / (rho_i * rho_i) + p_j / (rho_j * rho_j));

            double vx = sys->p[j].vx - sys->p[i].vx;
            double vy = sys->p[j].vy - sys->p[i].vy;
            double vz = sys->p[j].vz - sys->p[i].vz;
            double vr = vx * dx + vy * dy + vz * dz;

            double visc = 0.0;
            if (vr < 0.0) {
                double alpha = 0.1 * h * cs;
                double beta = 0.0;
                double phi = h * vr / (r * r + 0.01 * h * h);
                visc = (-alpha * cs * phi + beta * phi * phi) / (0.5 * (rho_i + rho_j));
            }

            double force = sys->p[j].m * (p_term + visc) * r_grad / r;
            sys->ax[i] -= force * dx;
            sys->ay[i] -= force * dy;
            sys->az[i] -= force * dz;
        }
    }
}

void sph_xsph_velocity(SPHSystem *sys, double epsilon) {
    (void)sys; (void)epsilon;
}

void sph_tensile_correction(SPHSystem *sys, double alpha) {
    (void)sys; (void)alpha;
}

int sph_free_surface_detect(SPHSystem *sys, double threshold) {
    int count = 0;
    for (int i = 0; i < sys->n; i++) {
        if (sys->p[i].rho < threshold * sys->rho0) {
            count++;
        }
    }
    return count;
}

void sph_create_boundary_box(SPHSystem *sys,
                              double x0, double y0, double z0,
                              double x1, double y1, double z1,
                              double spacing) {
    double h = spacing;
    for (double x = x0; x <= x1; x += h) {
        for (double y = y0; y <= y1; y += h) {
            for (double z = z0; z <= z1; z += h) {
                int on_surface = (fabs(x - x0) < h * 0.5 || fabs(x - x1) < h * 0.5 ||
                                  fabs(y - y0) < h * 0.5 || fabs(y - y1) < h * 0.5 ||
                                  fabs(z - z0) < h * 0.5 || fabs(z - z1) < h * 0.5);
                if (on_surface) {
                    sph_add_particle(sys, x, y, z, 0.0, 0.0, 0.0, SPH_BOUNDARY);
                }
            }
        }
    }
}

void sph_step(SPHSystem *sys, double dt) {
    sph_build_cell_list(sys);
    sph_compute_density(sys);
    sph_pressure_eos(sys, SPH_EOS_TAIT);
    sph_compute_forces(sys);

    for (int i = 0; i < sys->n; i++) {
        if (sys->p[i].type == SPH_BOUNDARY) continue;
        sys->p[i].vx += sys->ax[i] * dt;
        sys->p[i].vy += sys->ay[i] * dt;
        sys->p[i].vz += sys->az[i] * dt;
        sys->p[i].x += sys->p[i].vx * dt;
        sys->p[i].y += sys->p[i].vy * dt;
        sys->p[i].z += sys->p[i].vz * dt;
    }
}

void sph_write_vtk(const SPHSystem *sys, const char *fname) {
    FILE *fp = NULL;
    fopen_s(&fp, fname, "w");
    if (!fp) return;

    fprintf(fp, "# vtk DataFile Version 3.0\n");
    fprintf(fp, "SPH particles\n");
    fprintf(fp, "ASCII\n");
    fprintf(fp, "DATASET POLYDATA\n");
    fprintf(fp, "POINTS %d float\n", sys->n);
    for (int i = 0; i < sys->n; i++) {
        fprintf(fp, "%f %f %f\n", sys->p[i].x, sys->p[i].y, sys->p[i].z);
    }
    fprintf(fp, "POINT_DATA %d\n", sys->n);
    fprintf(fp, "SCALARS density float 1\n");
    fprintf(fp, "LOOKUP_TABLE default\n");
    for (int i = 0; i < sys->n; i++) {
        fprintf(fp, "%f\n", sys->p[i].rho);
    }
    fclose(fp);
}
