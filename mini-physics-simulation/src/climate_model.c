#include "climate_model.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define M_PI 3.14159265358979323846

void swe_init(SWEModel *m, int nx, int ny, double dx, double dy, double dt,
              double g, double f0, double beta) {
    m->nx = nx; m->ny = ny; m->dx = dx; m->dy = dy; m->dt = dt;
    m->g = g; m->f0 = f0; m->beta = beta;
    m->grid_type = SWE_GRID_ARAKAWA_C;
    m->advection_scheme = SWE_ADVECT_SEMI_LAGRANG;
    m->time_integrator = SWE_TIME_RK4;

    size_t sz = (size_t)nx * ny;
    m->h     = (double *)calloc(sz, sizeof(double));
    m->u     = (double *)calloc(sz, sizeof(double));
    m->v     = (double *)calloc(sz, sizeof(double));
    m->h_new = (double *)calloc(sz, sizeof(double));
    m->u_new = (double *)calloc(sz, sizeof(double));
    m->v_new = (double *)calloc(sz, sizeof(double));
    m->hup   = (double *)calloc(sz, sizeof(double));
    m->hvp   = (double *)calloc(sz, sizeof(double));
    m->hu    = (double *)calloc(sz, sizeof(double));
    m->hv    = (double *)calloc(sz, sizeof(double));
}

void swe_free(SWEModel *m) {
    free(m->h); free(m->u); free(m->v);
    free(m->h_new); free(m->u_new); free(m->v_new);
    free(m->hup); free(m->hvp); free(m->hu); free(m->hv);
    memset(m, 0, sizeof(*m));
}

void swe_grid_arakawa_htou(SWEModel *m) {
    for (int j = 0; j < m->ny; j++) {
        for (int i = 0; i < m->nx - 1; i++) {
            size_t idx = (size_t)j * m->nx + i;
            m->hu[idx] = (m->h[idx] + m->h[idx + 1]) * 0.5 * m->u[idx];
        }
    }
    for (int j = 0; j < m->ny - 1; j++) {
        for (int i = 0; i < m->nx; i++) {
            size_t idx = (size_t)j * m->nx + i;
            m->hv[idx] = (m->h[idx] + m->h[idx + m->nx]) * 0.5 * m->v[idx];
        }
    }
}

void swe_grid_arakawa_uhat(SWEModel *m) {
    (void)m;
}

void swe_coriolis(SWEModel *m) {
    for (int j = 0; j < m->ny; j++) {
        double y = j * m->dy;
        double f = m->f0 + m->beta * y;
        for (int i = 0; i < m->nx; i++) {
            size_t idx = (size_t)j * m->nx + i;
            double u_old = m->u[idx], v_old = m->v[idx];
            m->u[idx] += m->dt * f * v_old;
            m->v[idx] -= m->dt * f * u_old;
        }
    }
}

void swe_pressure_gradient(SWEModel *m) {
    for (int j = 1; j < m->ny - 1; j++) {
        for (int i = 1; i < m->nx - 1; i++) {
            size_t idx = (size_t)j * m->nx + i;
            double dhdx = (m->h[idx + 1] - m->h[idx - 1]) / (2.0 * m->dx);
            double dhdy = (m->h[idx + m->nx] - m->h[idx - m->nx]) / (2.0 * m->dy);
            m->u[idx] -= m->dt * m->g * dhdx;
            m->v[idx] -= m->dt * m->g * dhdy;
        }
    }
}

static void swe_compute_divergence(SWEModel *m) {
    for (int j = 1; j < m->ny - 1; j++) {
        for (int i = 1; i < m->nx - 1; i++) {
            size_t idx = (size_t)j * m->nx + i;
            double dhu = (m->hu[idx + 1] - m->hu[idx - 1]) / (2.0 * m->dx);
            double dhv = (m->hv[idx + m->nx] - m->hv[idx - m->nx]) / (2.0 * m->dy);
            m->h_new[idx] = m->h[idx] - m->dt * (dhu + dhv);
        }
    }
    memcpy(m->h, m->h_new, (size_t)m->nx * m->ny * sizeof(double));
}

void swe_advection_upwind(SWEModel *m) {
    for (int j = 1; j < m->ny - 1; j++) {
        for (int i = 1; i < m->nx - 1; i++) {
            size_t idx = (size_t)j * m->nx + i;
            double u = m->u[idx], v = m->v[idx];
            double dhdx, dhdy;
            if (u > 0)
                dhdx = (m->h[idx] - m->h[idx - 1]) / m->dx;
            else
                dhdx = (m->h[idx + 1] - m->h[idx]) / m->dx;
            if (v > 0)
                dhdy = (m->h[idx] - m->h[idx - m->nx]) / m->dy;
            else
                dhdy = (m->h[idx + m->nx] - m->h[idx]) / m->dy;
            m->h_new[idx] = m->h[idx] - m->dt * (u * dhdx + v * dhdy);
        }
    }
    memcpy(m->h, m->h_new, (size_t)m->nx * m->ny * sizeof(double));
}

void swe_advection_semi_lagrangian(SWEModel *m) {
    double dt = m->dt;
    for (int j = 0; j < m->ny; j++) {
        for (int i = 0; i < m->nx; i++) {
            size_t idx = (size_t)j * m->nx + i;
            double x_dep = (double)i - m->u[idx] * dt / m->dx;
            double y_dep = (double)j - m->v[idx] * dt / m->dy;

            int i0 = (int)floor(x_dep), j0 = (int)floor(y_dep);
            if (i0 < 0) i0 = 0; if (i0 >= m->nx - 1) i0 = m->nx - 2;
            if (j0 < 0) j0 = 0; if (j0 >= m->ny - 1) j0 = m->ny - 2;

            double fx = x_dep - i0, fy = y_dep - j0;
            size_t i00 = (size_t)j0 * m->nx + i0;
            size_t i10 = i00 + 1;
            size_t i01 = i00 + m->nx;
            size_t i11 = i01 + 1;

            m->h_new[idx] = (1.0 - fx) * (1.0 - fy) * m->h[i00]
                          + fx * (1.0 - fy) * m->h[i10]
                          + (1.0 - fx) * fy * m->h[i01]
                          + fx * fy * m->h[i11];
        }
    }
    memcpy(m->h, m->h_new, (size_t)m->nx * m->ny * sizeof(double));
}

void swe_advection_centered(SWEModel *m) {
    for (int j = 1; j < m->ny - 1; j++) {
        for (int i = 1; i < m->nx - 1; i++) {
            size_t idx = (size_t)j * m->nx + i;
            double dhdx = (m->h[idx + 1] - m->h[idx - 1]) / (2.0 * m->dx);
            double dhdy = (m->h[idx + m->nx] - m->h[idx - m->nx]) / (2.0 * m->dy);
            m->h_new[idx] = m->h[idx] - m->dt * (m->u[idx] * dhdx + m->v[idx] * dhdy);
        }
    }
    memcpy(m->h, m->h_new, (size_t)m->nx * m->ny * sizeof(double));
}

void swe_step_leapfrog(SWEModel *m) {
    swe_advection_semi_lagrangian(m);
    swe_coriolis(m);
    swe_pressure_gradient(m);
}

void swe_step_rk4(SWEModel *m) {
    int nx = m->nx, ny = m->ny;
    size_t sz = (size_t)nx * ny;

    double *h0 = (double *)malloc(sz * sizeof(double));
    double *u0 = (double *)malloc(sz * sizeof(double));
    double *v0 = (double *)malloc(sz * sizeof(double));
    memcpy(h0, m->h, sz * sizeof(double));
    memcpy(u0, m->u, sz * sizeof(double));
    memcpy(v0, m->v, sz * sizeof(double));

    for (int stage = 0; stage < 4; stage++) {
        double rk_a[] = {0.0, 0.5, 0.5, 1.0};
        double rk_b[] = {1.0/6.0, 1.0/3.0, 1.0/3.0, 1.0/6.0};

        if (stage > 0) {
            swe_advection_semi_lagrangian(m);
            swe_coriolis(m);
            swe_pressure_gradient(m);
        }
        swe_advection_semi_lagrangian(m);
        swe_coriolis(m);

        if (stage < 3) {
            for (int j = 0; j < ny; j++) {
                for (int i = 0; i < nx; i++) {
                    size_t idx = (size_t)j * nx + i;
                    m->h[idx] = h0[idx] + rk_a[stage + 1] * (m->h_new[idx] - h0[idx]);
                    m->u[idx] = u0[idx] + rk_a[stage + 1] * (m->u_new[idx] - u0[idx]);
                    m->v[idx] = v0[idx] + rk_a[stage + 1] * (m->v_new[idx] - v0[idx]);
                }
            }
        }
    }

    memcpy(m->h, m->h_new, sz * sizeof(double));
    memcpy(m->u, m->u_new, sz * sizeof(double));
    memcpy(m->v, m->v_new, sz * sizeof(double));
    free(h0); free(u0); free(v0);
}

void swe_step(SWEModel *m) {
    if (m->time_integrator == SWE_TIME_RK4)
        swe_step_rk4(m);
    else
        swe_step_leapfrog(m);
}

void swe_set_gaussian_bump(SWEModel *m, double cx, double cy, double amp, double sigma) {
    for (int j = 0; j < m->ny; j++) {
        for (int i = 0; i < m->nx; i++) {
            double dx = (i - cx) * m->dx;
            double dy = (j - cy) * m->dy;
            double r2 = (dx * dx + dy * dy) / (2.0 * sigma * sigma);
            size_t idx = (size_t)j * m->nx + i;
            m->h[idx] = 1.0 + amp * exp(-r2);
            m->u[idx] = 0.0; m->v[idx] = 0.0;
        }
    }
}

void swe_set_rossby_wave(SWEModel *m, double kx, double ky, double amp) {
    for (int j = 0; j < m->ny; j++) {
        for (int i = 0; i < m->nx; i++) {
            double phase = kx * i * m->dx + ky * j * m->dy;
            size_t idx = (size_t)j * m->nx + i;
            m->h[idx] = 1.0 + amp * sin(phase);
            m->u[idx] = 0.0; m->v[idx] = 0.0;
        }
    }
}

double swe_total_energy(const SWEModel *m) {
    double E = 0.0;
    for (int j = 0; j < m->ny; j++) {
        for (int i = 0; i < m->nx; i++) {
            size_t idx = (size_t)j * m->nx + i;
            double ke = 0.5 * m->h[idx] * (m->u[idx] * m->u[idx] + m->v[idx] * m->v[idx]);
            double pe = 0.5 * m->g * m->h[idx] * m->h[idx];
            E += ke + pe;
        }
    }
    return E * m->dx * m->dy;
}

double swe_total_mass(const SWEModel *m) {
    double M = 0.0;
    for (int j = 0; j < m->ny; j++) {
        for (int i = 0; i < m->nx; i++) {
            M += m->h[(size_t)j * m->nx + i];
        }
    }
    return M * m->dx * m->dy;
}

void rad_init(RadModel *r, int nlat, int nlon, double S0, double dt) {
    r->nlat = nlat; r->nlon = nlon;
    r->S0 = S0;
    r->sigma_sb = 5.670374419e-8;
    r->emissivity = 0.95;
    r->tau_atm = 0.6;
    r->heat_capacity = 4.0e6;
    r->dt = dt;

    size_t sz = (size_t)nlat * nlon;
    r->T      = (double *)calloc(sz, sizeof(double));
    r->T_new  = (double *)calloc(sz, sizeof(double));
    r->albedo = (double *)calloc(sz, sizeof(double));
    r->solar  = (double *)calloc(sz, sizeof(double));
    r->lw_out = (double *)calloc(sz, sizeof(double));

    for (size_t i = 0; i < sz; i++) {
        r->T[i] = 288.0;
        r->albedo[i] = 0.3;
    }
}

void rad_free(RadModel *r) {
    free(r->T); free(r->T_new);
    free(r->albedo); free(r->solar); free(r->lw_out);
}

void rad_compute_insolation(RadModel *r, double day_of_year) {
    double decl = 23.44 * M_PI / 180.0 * sin(2.0 * M_PI * (day_of_year - 80.0) / 365.0);
    for (int j = 0; j < r->nlat; j++) {
        double lat = -M_PI / 2.0 + (double)(j + 0.5) * M_PI / r->nlat;
        double cos_zen = sin(lat) * sin(decl) + cos(lat) * cos(decl);
        if (cos_zen < 0.0) cos_zen = 0.0;
        for (int i = 0; i < r->nlon; i++) {
            size_t idx = (size_t)j * r->nlon + i;
            r->solar[idx] = r->S0 * cos_zen / M_PI;
        }
    }
}

void rad_compute_longwave(RadModel *r) {
    for (int j = 0; j < r->nlat; j++) {
        for (int i = 0; i < r->nlon; i++) {
            size_t idx = (size_t)j * r->nlon + i;
            r->lw_out[idx] = r->emissivity * r->sigma_sb * r->T[idx] * r->T[idx] * r->T[idx] * r->T[idx];
        }
    }
}

void rad_energy_balance(RadModel *r) {
    double dt = r->dt;
    double cap = r->heat_capacity;
    for (int j = 0; j < r->nlat; j++) {
        for (int i = 0; i < r->nlon; i++) {
            size_t idx = (size_t)j * r->nlon + i;
            double net = (1.0 - r->albedo[idx]) * r->solar[idx] - r->lw_out[idx];
            r->T_new[idx] = r->T[idx] + dt * net / cap;
        }
    }
    memcpy(r->T, r->T_new, (size_t)r->nlat * r->nlon * sizeof(double));
}

void rad_greenhouse_simple(RadModel *r, double tau) {
    r->tau_atm = tau;
    double eps_atm = tau;
    for (int j = 0; j < r->nlat; j++) {
        for (int i = 0; i < r->nlon; i++) {
            size_t idx = (size_t)j * r->nlon + i;
            double T_sfc = r->T[idx];
            double oLR = r->sigma_sb * T_sfc * T_sfc * T_sfc * T_sfc;
            r->lw_out[idx] = oLR * (1.0 - eps_atm);
        }
    }
}

void rad_write_netcdf(const RadModel *r, const char *fname) {
    (void)r;
    FILE *fp = NULL;
    fopen_s(&fp, fname, "w");
    if (fp) fclose(fp);
}

void swe_output_vtk(const SWEModel *m, const char *fname, int step) {
    char buf[256];
    sprintf_s(buf, sizeof(buf), "%s_%06d.vtk", fname, step);
    FILE *fp = NULL;
    fopen_s(&fp, buf, "w");
    if (!fp) return;

    fprintf(fp, "# vtk DataFile Version 3.0\n");
    fprintf(fp, "SWE output step %d\n", step);
    fprintf(fp, "ASCII\n");
    fprintf(fp, "DATASET STRUCTURED_POINTS\n");
    fprintf(fp, "DIMENSIONS %d %d 1\n", m->nx, m->ny);
    fprintf(fp, "ORIGIN 0 0 0\n");
    fprintf(fp, "SPACING %f %f 1\n", m->dx, m->dy);
    fprintf(fp, "POINT_DATA %d\n", m->nx * m->ny);
    fprintf(fp, "SCALARS height float 1\n");
    fprintf(fp, "LOOKUP_TABLE default\n");
    for (int j = 0; j < m->ny; j++) {
        for (int i = 0; i < m->nx; i++) {
            fprintf(fp, "%f\n", m->h[(size_t)j * m->nx + i]);
        }
    }
    fclose(fp);
}
