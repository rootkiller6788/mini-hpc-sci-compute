#include "nbody_sim.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <string.h>

#define M_PI 3.14159265358979323846

typedef struct {
    double bulge_mass;
    double disk_mass;
    double halo_mass;
    double disk_radius;
    double scale_height;
    double halo_radius;
} GalaxyParams;

static double rand_normal(void) {
    double u1 = (double)rand() / RAND_MAX;
    double u2 = (double)rand() / RAND_MAX;
    return sqrt(-2.0 * log(u1 + 1e-12)) * cos(2.0 * M_PI * u2);
}

static void init_bulge(NBodySys *sys, int start, int n, GalaxyParams *gp, Vec3 center, double v_scale) {
    for (int i = 0; i < n; i++) {
        int idx = start + i;
        double r = fabs(rand_normal()) * gp->disk_radius * 0.2;
        double theta = (double)rand() / RAND_MAX * 2.0 * M_PI;
        double phi = acos(2.0 * (double)rand() / RAND_MAX - 1.0);

        sys->p[idx].pos.x = center.x + r * sin(phi) * cos(theta);
        sys->p[idx].pos.y = center.y + r * sin(phi) * sin(theta);
        sys->p[idx].pos.z = center.z + r * cos(phi);

        double vr = sqrt(sys->G * gp->bulge_mass / (r + 0.1)) * v_scale;
        sys->p[idx].vel.x = -vr * sin(theta);
        sys->p[idx].vel.y =  vr * cos(theta);
        sys->p[idx].vel.z = 0.0;
        sys->p[idx].m = gp->bulge_mass / n;
    }
}

static void init_disk(NBodySys *sys, int start, int n, GalaxyParams *gp, Vec3 center, double v_scale) {
    for (int i = 0; i < n; i++) {
        int idx = start + i;
        double r = fabs(rand_normal()) * gp->disk_radius;
        while (r > gp->disk_radius * 2.0) r = fabs(rand_normal()) * gp->disk_radius;
        double theta = (double)rand() / RAND_MAX * 2.0 * M_PI;
        double z = rand_normal() * gp->scale_height;

        sys->p[idx].pos.x = center.x + r * cos(theta);
        sys->p[idx].pos.y = center.y + r * sin(theta);
        sys->p[idx].pos.z = center.z + z;

        double M_enc = 0.0;
        {
            double a = gp->disk_radius;
            M_enc = gp->disk_mass * r * r / ((r + a) * (r + a));
        }
        double vc = sqrt(sys->G * (gp->bulge_mass + gp->halo_mass * r / gp->halo_radius + M_enc) / (r + 0.1));
        vc *= v_scale;

        double pert_r = rand_normal() * 0.05 * vc;
        double pert_t = rand_normal() * 0.05 * vc;

        sys->p[idx].vel.x = -vc * sin(theta) + pert_r * cos(theta) - pert_t * sin(theta);
        sys->p[idx].vel.y =  vc * cos(theta) + pert_r * sin(theta) + pert_t * cos(theta);
        sys->p[idx].vel.z = rand_normal() * 0.05 * vc;
        sys->p[idx].m = gp->disk_mass / n;
    }
}

static void init_halo(NBodySys *sys, int start, int n, GalaxyParams *gp, Vec3 center, double v_scale) {
    for (int i = 0; i < n; i++) {
        int idx = start + i;
        double r = gp->halo_radius * pow((double)rand() / RAND_MAX, 0.333);
        double theta = (double)rand() / RAND_MAX * 2.0 * M_PI;
        double phi = acos(2.0 * (double)rand() / RAND_MAX - 1.0);

        sys->p[idx].pos.x = center.x + r * sin(phi) * cos(theta);
        sys->p[idx].pos.y = center.y + r * sin(phi) * sin(theta);
        sys->p[idx].pos.z = center.z + r * cos(phi);

        double vc = sqrt(sys->G * gp->halo_mass * r / (gp->halo_radius * gp->halo_radius + r * r));
        vc *= v_scale;
        double phi_v = theta + M_PI * 0.5;
        sys->p[idx].vel.x = vc * cos(phi_v);
        sys->p[idx].vel.y = vc * sin(phi_v);
        sys->p[idx].vel.z = 0.0;
        sys->p[idx].m = gp->halo_mass / n;
    }
}

static int write_vtk_particles(NBodySys *sys, const char *fname, int step) {
    char buf[256];
    sprintf_s(buf, sizeof(buf), "%s_%06d.vtk", fname, step);
    FILE *fp = NULL;
    fopen_s(&fp, buf, "w");
    if (!fp) return -1;

    fprintf(fp, "# vtk DataFile Version 3.0\n");
    fprintf(fp, "Galaxy particles step %d\n", step);
    fprintf(fp, "ASCII\n");
    fprintf(fp, "DATASET POLYDATA\n");
    fprintf(fp, "POINTS %d float\n", sys->n);
    for (int i = 0; i < sys->n; i++) {
        fprintf(fp, "%f %f %f\n", sys->p[i].pos.x, sys->p[i].pos.y, sys->p[i].pos.z);
    }
    fprintf(fp, "POINT_DATA %d\n", sys->n);
    fprintf(fp, "SCALARS mass float 1\n");
    fprintf(fp, "LOOKUP_TABLE default\n");
    for (int i = 0; i < sys->n; i++) {
        fprintf(fp, "%f\n", sys->p[i].m);
    }
    fclose(fp);
    return 0;
}

int main(void) {
    srand((unsigned int)42);
    int n_bulge = 2000;
    int n_disk  = 8000;
    int n_halo  = 5000;
    int n_total = n_bulge + n_disk + n_halo;

    printf("=== Galaxy Formation Demo ===\n");
    printf("Total particles: %d (bulge=%d, disk=%d, halo=%d)\n", n_total, n_bulge, n_disk, n_halo);

    NBodySys sys;
    nbody_init(&sys, n_total, 1.0, 0.05);
    nbody_set_method(&sys, NBODY_BARNES_HUT);

    GalaxyParams gp;
    gp.bulge_mass   = 5.0;
    gp.disk_mass    = 20.0;
    gp.halo_mass    = 50.0;
    gp.disk_radius  = 5.0;
    gp.scale_height = 0.3;
    gp.halo_radius  = 15.0;

    Vec3 center = {0.0, 0.0, 0.0};

    printf("Initializing components...\n");
    init_bulge(&sys, 0, n_bulge, &gp, center, 1.0);
    init_disk(&sys, n_bulge, n_disk, &gp, center, 1.0);
    init_halo(&sys, n_bulge + n_disk, n_halo, &gp, center, 0.8);

    printf("Starting integration (Barnes-Hut, theta=0.7, dt=0.01)...\n");

    double dt = 0.01;
    int steps = 500;

    FILE *f_energy = NULL;
    fopen_s(&f_energy, "galaxy_energy.csv", "w");
    fprintf(f_energy, "step,T,KE,PE,Etot,ang_mom\n");

    for (int step = 0; step <= steps; step++) {
        nbody_barnes_hut(&sys, dt, 0.7);

        if (step % 50 == 0) {
            double KE = 0.0, PE = 0.0;
            double Lx = 0.0, Ly = 0.0, Lz = 0.0;

            for (int i = 0; i < n_total; i++) {
                double v2 = sys.p[i].vel.x * sys.p[i].vel.x
                          + sys.p[i].vel.y * sys.p[i].vel.y
                          + sys.p[i].vel.z * sys.p[i].vel.z;
                KE += 0.5 * sys.p[i].m * v2;

                double rx = sys.p[i].pos.x, ry = sys.p[i].pos.y, rz = sys.p[i].pos.z;
                double vx = sys.p[i].vel.x, vy = sys.p[i].vel.y, vz = sys.p[i].vel.z;
                Lx += sys.p[i].m * (ry * vz - rz * vy);
                Ly += sys.p[i].m * (rz * vx - rx * vz);
                Lz += sys.p[i].m * (rx * vy - ry * vx);

                for (int j = i + 1; j < n_total; j++) {
                    double dx = sys.p[j].pos.x - rx;
                    double dy = sys.p[j].pos.y - ry;
                    double dz = sys.p[j].pos.z - rz;
                    double r = sqrt(dx*dx + dy*dy + dz*dz);
                    if (r > 1e-10) PE -= sys.G * sys.p[i].m * sys.p[j].m / r;
                }
            }

            double Etot = KE + PE;
            double L = sqrt(Lx*Lx + Ly*Ly + Lz*Lz);

            printf("Step %3d: | KE=%8.2f PE=%9.2f Etot=%9.2f | L=%8.2f\n",
                   step, KE, PE, Etot, L);
            fprintf(f_energy, "%d,%f,%f,%f,%f,%f\n", step, 0.0, KE, PE, Etot, L);
            write_vtk_particles(&sys, "galaxy", step);
        }
    }

    fclose(f_energy);
    nbody_free(&sys);

    printf("Done.\n");
    printf("Outputs: galaxy_energy.csv, galaxy_*.vtk\n");
    printf("View VTK files with ParaView/VisIt for visualization.\n");

    FILE *f_summary = NULL;
    fopen_s(&f_summary, "galaxy_summary.txt", "w");
    fprintf(f_summary, "Galaxy Simulation Summary\n");
    fprintf(f_summary, "========================\n");
    fprintf(f_summary, "Total particles: %d\n", n_total);
    fprintf(f_summary, "  Bulge: %d (mass=%.2f)\n", n_bulge, gp.bulge_mass);
    fprintf(f_summary, "  Disk:  %d (mass=%.2f, radius=%.2f)\n", n_disk, gp.disk_mass, gp.disk_radius);
    fprintf(f_summary, "  Halo:  %d (mass=%.2f, radius=%.2f)\n", n_halo, gp.halo_mass, gp.halo_radius);
    fprintf(f_summary, "Method: Barnes-Hut (theta=0.7)\n");
    fprintf(f_summary, "Steps: %d, dt=%.3f\n", steps, dt);
    fprintf(f_summary, "G = %.2f\n", sys.G);
    fclose(f_summary);

    printf("\n  _______  _______  __   __  _______    _______\n");
    printf(" |       ||       ||  |_|  ||       |  |       |\n");
    printf(" |    ___||   _   ||       ||    ___|  |    _  |\n");
    printf(" |   | __ |  | |  ||       ||   |___   |   |_| |\n");
    printf(" |   ||  ||  |_|  ||       ||    ___|  |    ___|\n");
    printf(" |   |_| ||       || ||_|| ||   |___   |   |\n");
    printf(" |_______||_______||_|   |_||_______|  |___|\n");
    printf("\n  Galaxy simulation complete!\n\n");
    return 0;
}
