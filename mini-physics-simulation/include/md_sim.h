#ifndef MD_SIM_H
#define MD_SIM_H

#include <stddef.h>

typedef struct {
    double x, y, z;
    double vx, vy, vz;
    double fx, fy, fz;
    double mass;
    int    type;
} Atom;

typedef struct {
    int  *list;
    int   max_neigh;
    int   n_neigh;
} NeighborList;

typedef struct {
    Atom   *atoms;
    int     n;
    int     n_types;
    double  box[3];
    double  box_half[3];
    double  r_cut;
    double  skin;
    int     ensemble;

    double  epsilon;
    double  sigma;
    double  eps_mix[4];
    double  sig_mix[4];

    NeighborList *nlist;
    int    build_nlist_every;
    int    step_count;

    double dt;
    double target_T;
    double tau_T;
    double Q_hoover;
    double xi_hoover;
} MDSystem;

#define MD_NVE  0
#define MD_NVT  1

#define MD_THERMO_NONE      0
#define MD_THERMO_ANDERSEN  1
#define MD_THERMO_BERENDSEN 2
#define MD_THERMO_NOSE      3

#ifdef __cplusplus
extern "C" {
#endif

void md_init(MDSystem *sys, int n, double box_x, double box_y, double box_z,
             double r_cut, double skin, double dt);
void md_free(MDSystem *sys);

void md_set_lj_params(MDSystem *sys, double epsilon, double sigma);
void md_set_ensemble(MDSystem *sys, int ensemble, double T);
void md_set_thermostat(MDSystem *sys, int thermo, double relax);

void md_apply_pbc(MDSystem *sys);
double md_minimum_image(double dx, double half_box);

void md_compute_forces(MDSystem *sys);
double md_lj_potential(double r2, double eps, double sig);
void md_lj_force(double r2, double dx, double dy, double dz,
                 double eps, double sig, double *fx, double *fy, double *fz);

void md_build_neighbor_list(MDSystem *sys);
int  md_need_rebuild_nlist(MDSystem *sys);

void md_velocity_verlet_step(MDSystem *sys);

void md_andersen_thermostat(MDSystem *sys, double T, double nu);
void md_berendsen_thermostat(MDSystem *sys, double T, double tau);
void md_nose_hoover_init(MDSystem *sys, double T, double Q);
void md_nose_hoover_step(MDSystem *sys);

double md_temperature(const MDSystem *sys);
double md_kinetic_energy(const MDSystem *sys);
double md_potential_energy(const MDSystem *sys);
double md_total_energy(const MDSystem *sys);

void md_rdf(const MDSystem *sys, double *hist, int nbins, double dr, int samples);
void md_write_xyz(const MDSystem *sys, const char *fname, const char *comment);

#ifdef __cplusplus
}
#endif

#endif
