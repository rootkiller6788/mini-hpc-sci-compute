#ifndef NBODY_SIM_H
#define NBODY_SIM_H

#include <stddef.h>

typedef struct { double x, y, z;               } Vec3;
typedef struct { Vec3 pos, vel, acc; double m; } Particle;
typedef struct {
    Vec3 center; double mass; int leaf;
    struct OctreeNode *children[8];
    double size;
} OctreeNode;

typedef struct {
    int nx, ny, nz;
    double *rho;
    double *phi;
    double dx;
} PMGrid;

typedef struct {
    int    n;
    Particle *p;
    double G;
    double softening;
    int    method;
} NBodySys;

#define NBODY_DIRECT_SUM 0
#define NBODY_BARNES_HUT 1
#define NBODY_PM         2
#define NBODY_P3M        3

#ifdef __cplusplus
extern "C" {
#endif

Vec3  vec3_add(Vec3 a, Vec3 b);
Vec3  vec3_sub(Vec3 a, Vec3 b);
Vec3  vec3_scale(Vec3 a, double s);
double vec3_len(Vec3 a);
double vec3_dist(Vec3 a, Vec3 b);

void nbody_init(NBodySys *sys, int n, double G, double soften);
void nbody_free(NBodySys *sys);
void nbody_set_method(NBodySys *sys, int method);

void nbody_direct_sum(NBodySys *sys, double dt);
void nbody_barnes_hut(NBodySys *sys, double dt, double theta);
void nbody_pm_step(NBodySys *sys, double dt, int nx, int ny, int nz);
void nbody_p3m_step(NBodySys *sys, double dt, int nx, int ny, int nz, double r_short);

OctreeNode *octree_build(Particle *p, int n, Vec3 center, double size);
void        octree_free(OctreeNode *node);
void        octree_compute_mass(OctreeNode *node);
void        octree_accel(OctreeNode *node, Particle *p, double G, double soften, double theta);

void pm_assign_cic(Particle *p, int n, PMGrid *grid);
void pm_solve_poisson(PMGrid *grid, double G);
void pm_interpolate_force(Particle *p, int n, PMGrid *grid);

void nbody_verlet(NBodySys *sys, double dt);

#ifdef __cplusplus
}
#endif

#endif
