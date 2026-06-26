#include "cfd_sim.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

int main(void) {
    int nx = 400, ny = 100;
    double tau = 0.6;
    double dx = 1.0, dt = 1.0;

    LBMGrid g;
    lbm_init(&g, nx, ny, tau, dx, dt);

    lbm_set_bc(&g, 0, LBM_BC_BOUNCE_BACK);
    lbm_set_bc(&g, 1, LBM_BC_BOUNCE_BACK);
    lbm_set_bc(&g, 2, LBM_BC_PERIODIC);
    lbm_set_bc(&g, 3, LBM_BC_PERIODIC);

    lbm_init_equilibrium(&g, 1.0, 0.05, 0.0);

    int *obst = (int *)calloc((size_t)nx * ny, sizeof(int));
    double cx = 100.0, cy = 50.0, r2 = 64.0;
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            double dx2 = (double)i - cx, dy2 = (double)j - cy;
            if (dx2 * dx2 + dy2 * dy2 < r2) obst[(size_t)j * nx + i] = 1;
        }
    }

    double Re = 100.0;
    double u_char = 0.05, L_char = 16.0;
    lbm_set_tau_from_Re(&g, Re, u_char, L_char);
    printf("Flow past cylinder: Re=%.1f, tau=%.4f, omega=%.4f\n",
           Re, g.tau, g.omega);

    for (int step = 0; step < 5000; step++) {
        lbm_collide_bgk(&g);
        lbm_stream(&g);
        lbm_bounce_back_obstacle(&g, obst);
        lbm_apply_bc(&g);
        lbm_macro(&g);

        if (step % 500 == 0) {
            double avg_u = 0.0;
            for (int j = 0; j < ny; j++) {
                for (int i = 0; i < nx; i++) {
                    size_t idx = (size_t)j * nx + i;
                    avg_u += g.ux[idx];
                }
            }
            avg_u /= (double)(nx * ny);
            printf("Step %4d: avg U = %.6f\n", step, avg_u);
        }

        if (step % 1000 == 0) lbm_output_vtk(&g, "cfd_cylinder", step);
    }

    free(obst);
    lbm_free(&g);
    printf("Done. VTK files: cfd_cylinder_*.vtk\n");
    return 0;
}
