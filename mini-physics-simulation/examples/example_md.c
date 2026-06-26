#include "md_sim.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

static double rand_gauss(void) {
    double u1 = (double)rand() / RAND_MAX;
    double u2 = (double)rand() / RAND_MAX;
    return sqrt(-2.0 * log(u1 + 1e-12)) * cos(2.0 * 3.141592653589793 * u2);
}

int main(void) {
    srand((unsigned int)time(NULL));
    int n = 216;
    double box = 7.0;
    MDSystem sys;
    md_init(&sys, n, box, box, box, 2.5, 0.3, 0.001);
    md_set_lj_params(&sys, 1.0, 1.0);
    md_set_ensemble(&sys, MD_NVT, 1.0);

    int n_side = (int)ceil(pow((double)n, 1.0/3.0));
    double spacing = box / n_side;
    int idx = 0;
    for (int i = 0; i < n_side && idx < n; i++) {
        for (int j = 0; j < n_side && idx < n; j++) {
            for (int k = 0; k < n_side && idx < n; k++) {
                sys.atoms[idx].x = (i + 1) * spacing;
                sys.atoms[idx].y = (j + 1) * spacing;
                sys.atoms[idx].z = (k + 1) * spacing;
                sys.atoms[idx].vx = rand_gauss() * 0.1;
                sys.atoms[idx].vy = rand_gauss() * 0.1;
                sys.atoms[idx].vz = rand_gauss() * 0.1;
                sys.atoms[idx].mass = 1.0;
                idx++;
            }
        }
    }

    md_build_neighbor_list(&sys);

    printf("MD simulation: %d Ar atoms, LJ (eps=1, sig=1), NVT T=1.0, dt=0.001\n", n);
    printf("Step     T           KE          PE          Etot\n");

    FILE *fp = NULL;
    fopen_s(&fp, "md_energy.csv", "w");
    fprintf(fp, "step,T,KE,PE,Etot\n");

    double *rdf_hist = (double *)calloc(100, sizeof(double));

    for (int step = 0; step < 1000; step++) {
        md_velocity_verlet_step(&sys);
        md_berendsen_thermostat(&sys, sys.target_T, 1.0);

        if (step % 100 == 0) {
            md_compute_forces(&sys);
            double T = md_temperature(&sys);
            double KE = md_kinetic_energy(&sys);
            double PE = md_potential_energy(&sys);
            double Etot = KE + PE;
            printf("%4d    %8.4f  %10.4f  %10.4f  %10.4f\n", step, T, KE, PE, Etot);
            fprintf(fp, "%d,%f,%f,%f,%f\n", step, T, KE, PE, Etot);
        }

        if (step >= 500 && step % 10 == 0) {
            md_rdf(&sys, rdf_hist, 100, 0.05, 1);
        }
    }

    fclose(fp);

    FILE *fp2 = NULL;
    fopen_s(&fp2, "md_rdf.csv", "w");
    fprintf(fp2, "r,g(r)\n");
    for (int i = 0; i < 100; i++) {
        double r = (i + 0.5) * 0.05;
        fprintf(fp2, "%f,%f\n", r, rdf_hist[i]);
    }
    fclose(fp2);

    md_write_xyz(&sys, "md_final.xyz", "MD final configuration");

    free(rdf_hist);
    md_free(&sys);
    printf("Done. Outputs: md_energy.csv, md_rdf.csv, md_final.xyz\n");
    return 0;
}
