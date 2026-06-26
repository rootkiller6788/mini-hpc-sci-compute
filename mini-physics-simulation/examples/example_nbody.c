#include "nbody_sim.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

int main(void) {
    srand((unsigned int)time(NULL));
    int n = 500;
    NBodySys sys;
    nbody_init(&sys, n, 1.0, 0.01);

    for (int i = 0; i < n; i++) {
        double r = (double)rand() / RAND_MAX * 5.0;
        double theta = (double)rand() / RAND_MAX * 2.0 * 3.141592653589793;
        double phi = acos(2.0 * (double)rand() / RAND_MAX - 1.0);
        sys.p[i].pos.x = r * sin(phi) * cos(theta);
        sys.p[i].pos.y = r * sin(phi) * sin(theta);
        sys.p[i].pos.z = r * cos(phi);

        double orbit_v = sqrt(sys.G / (r + 0.1));
        double phi_v = (double)rand() / RAND_MAX * 2.0 * 3.141592653589793;
        sys.p[i].vel.x = orbit_v * sin(phi_v);
        sys.p[i].vel.y = orbit_v * cos(phi_v);
        sys.p[i].vel.z = 0.0;
        sys.p[i].m = 1.0 / n + ((double)rand() / RAND_MAX) * 0.01;
    }

    sys.p[0].m = 5.0;
    sys.p[0].pos.x = 0.0; sys.p[0].pos.y = 0.0; sys.p[0].pos.z = 0.0;
    sys.p[0].vel.x = 0.0; sys.p[0].vel.y = 0.0; sys.p[0].vel.z = 0.0;

    nbody_set_method(&sys, NBODY_BARNES_HUT);
    printf("N-body simulation: %d particles, Barnes-Hut, theta=0.7\n", n);

    FILE *fp = NULL;
    fopen_s(&fp, "nbody_trajectory.csv", "w");
    fprintf(fp, "step,id,x,y,z,vx,vy,vz\n");

    for (int step = 0; step < 200; step++) {
        nbody_barnes_hut(&sys, 0.01, 0.7);

        if (step % 20 == 0) {
            double ke = 0.0;
            for (int i = 0; i < n; i++) {
                double v2 = sys.p[i].vel.x * sys.p[i].vel.x
                          + sys.p[i].vel.y * sys.p[i].vel.y
                          + sys.p[i].vel.z * sys.p[i].vel.z;
                ke += 0.5 * sys.p[i].m * v2;
                fprintf(fp, "%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                        step, i, sys.p[i].pos.x, sys.p[i].pos.y, sys.p[i].pos.z,
                        sys.p[i].vel.x, sys.p[i].vel.y, sys.p[i].vel.z);
            }
            printf("Step %3d: KE = %.6f\n", step, ke);
        }
    }

    fclose(fp);
    nbody_free(&sys);
    printf("Done. Trajectory written to nbody_trajectory.csv\n");
    return 0;
}
