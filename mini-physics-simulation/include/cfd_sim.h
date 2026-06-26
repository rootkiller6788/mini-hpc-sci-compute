#ifndef CFD_SIM_H
#define CFD_SIM_H

#include <stddef.h>

#define D2Q9_N 9

typedef struct {
    int    nx, ny;
    double *f[D2Q9_N];
    double *f_new[D2Q9_N];
    double *rho;
    double *ux, *uy;
    double  tau;
    double  omega;
    double  dx, dt;
    int     bc_type[4];
    double  Re;
    int     turbulence;
} LBMGrid;

#define LBM_BC_BOUNCE_BACK 0
#define LBM_BC_PERIODIC    1
#define LBM_BC_ZOU_HE      2
#define LBM_BC_VELOCITY     3
#define LBM_BC_PRESSURE     4

typedef struct {
    double cx, cy;
} Cylinder;

#define LBM_TURB_NONE       0
#define LBM_TURB_SMAGORINSKY 1

#ifdef __cplusplus
extern "C" {
#endif

double lbm_eq(int k, double rho, double ux, double uy);

void lbm_init(LBMGrid *g, int nx, int ny, double tau, double dx, double dt);
void lbm_free(LBMGrid *g);
void lbm_set_bc(LBMGrid *g, int side, int type);
void lbm_set_velocity_bc(LBMGrid *g, int side, double ux, double uy);
void lbm_init_equilibrium(LBMGrid *g, double rho0, double ux0, double uy0);

void lbm_collide_bgk(LBMGrid *g);
void lbm_collide_smagorinsky(LBMGrid *g, double Cs);
void lbm_stream(LBMGrid *g);
void lbm_apply_bc(LBMGrid *g);
void lbm_macro(LBMGrid *g);
void lbm_step(LBMGrid *g);

void lbm_add_cylinder(LBMGrid *g, Cylinder cyl);
void lbm_bounce_back_obstacle(LBMGrid *g, int *obstacle);

double lbm_reynolds(double u_char, double L_char, double nu);
void lbm_set_tau_from_Re(LBMGrid *g, double Re, double u_char, double L_char);

void lbm_output_vtk(const LBMGrid *g, const char *fname, int step);

#ifdef __cplusplus
}
#endif

#endif
