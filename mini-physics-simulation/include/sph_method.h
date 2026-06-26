#ifndef SPH_METHOD_H
#define SPH_METHOD_H

#include <stddef.h>

typedef struct {
    double x, y, z;
    double vx, vy, vz;
    double rho;
    double p;
    double m;
    double h;
    int    type;
} SPHParticle;

typedef struct {
    SPHParticle *p;
    int    n;
    int    max_n;

    double h_sup;
    double rho0;
    double mass;
    double k;
    double gamma;
    double mu;
    double cs;

    double *density;
    double *pressure;
    double *ax, *ay, *az;

    int  *cell_list;
    int  *cell_index;
    double cell_size;
    int    nx, ny, nz;
    double world_min[3];
    double world_max[3];
} SPHSystem;

#define SPH_FLUID     0
#define SPH_BOUNDARY  1
#define SPH_DUMMY     2

#define SPH_KERNEL_CUBIC_SPLINE 0
#define SPH_KERNEL_WENDLAND     1

#define SPH_EOS_IDEAL_GAS 0
#define SPH_EOS_TAIT      1

#ifdef __cplusplus
extern "C" {
#endif

double sph_cubic_spline(double r, double h);
double sph_cubic_grad(double r, double h);
double sph_wendland(double r, double h);
double sph_wendland_grad(double r, double h);

void sph_init(SPHSystem *sys, int max_n, double h, double rho0,
              double k, double gamma, double mu);
void sph_free(SPHSystem *sys);

void sph_add_particle(SPHSystem *sys, double x, double y, double z,
                      double vx, double vy, double vz, int type);

void sph_build_cell_list(SPHSystem *sys);

void sph_compute_density(SPHSystem *sys);
void sph_pressure_eos(SPHSystem *sys, int eos_type);

void sph_compute_forces(SPHSystem *sys);

void sph_xsph_velocity(SPHSystem *sys, double epsilon);

void sph_tensile_correction(SPHSystem *sys, double alpha);

int  sph_free_surface_detect(SPHSystem *sys, double threshold);

void sph_create_boundary_box(SPHSystem *sys,
                              double x0, double y0, double z0,
                              double x1, double y1, double z1,
                              double spacing);

void sph_step(SPHSystem *sys, double dt);

void sph_write_vtk(const SPHSystem *sys, const char *fname);

#ifdef __cplusplus
}
#endif

#endif
