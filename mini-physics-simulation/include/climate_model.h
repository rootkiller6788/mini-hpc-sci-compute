#ifndef CLIMATE_MODEL_H
#define CLIMATE_MODEL_H

#include <stddef.h>

typedef struct {
    double u, v;
} Velocity2D;

typedef struct {
    int     nx, ny;
    double *h;
    double *u, *v;
    double *h_new, *u_new, *v_new;

    double  dx, dy;
    double  dt;
    double  g;
    double  f0, beta;

    int     grid_type;
    int     advection_scheme;
    int     time_integrator;

    double *hup, *hvp;
    double *hu,  *hv;
} SWEModel;

#define SWE_GRID_ARAKAWA_C 0
#define SWE_GRID_LATLON    1
#define SWE_GRID_CUBED     2

#define SWE_ADVECT_CENTERED     0
#define SWE_ADVECT_SEMI_LAGRANG 1
#define SWE_ADVECT_UPWIND       2

#define SWE_TIME_LEAPFROG 0
#define SWE_TIME_RK4      1

typedef struct {
    int    nlat, nlon;
    double *T;
    double *T_new;
    double *albedo;
    double *solar;
    double *lw_out;
    double  S0;
    double  sigma_sb;
    double  emissivity;
    double  tau_atm;
    double  heat_capacity;
    double  dt;
} RadModel;

#ifdef __cplusplus
extern "C" {
#endif

void swe_init(SWEModel *m, int nx, int ny, double dx, double dy, double dt,
              double g, double f0, double beta);
void swe_free(SWEModel *m);

void swe_grid_arakawa_htou(SWEModel *m);
void swe_grid_arakawa_uhat(SWEModel *m);

void swe_coriolis(SWEModel *m);

void swe_advection_semi_lagrangian(SWEModel *m);
void swe_advection_upwind(SWEModel *m);
void swe_advection_centered(SWEModel *m);

void swe_pressure_gradient(SWEModel *m);

void swe_step_leapfrog(SWEModel *m);
void swe_step_rk4(SWEModel *m);
void swe_step(SWEModel *m);

void swe_set_gaussian_bump(SWEModel *m, double cx, double cy, double amp, double sigma);
void swe_set_rossby_wave(SWEModel *m, double kx, double ky, double amp);

double swe_total_energy(const SWEModel *m);
double swe_total_mass(const SWEModel *m);

void rad_init(RadModel *r, int nlat, int nlon, double S0, double dt);
void rad_free(RadModel *r);
void rad_compute_insolation(RadModel *r, double day_of_year);
void rad_compute_longwave(RadModel *r);
void rad_energy_balance(RadModel *r);
void rad_greenhouse_simple(RadModel *r, double tau);

void rad_write_netcdf(const RadModel *r, const char *fname);

void swe_output_vtk(const SWEModel *m, const char *fname, int step);

#ifdef __cplusplus
}
#endif

#endif
