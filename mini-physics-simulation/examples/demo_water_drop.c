#include "sph_method.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <time.h>

static void create_water_block(SPHSystem *sys, double cx, double cy, double cz,
                                double w, double h, double d, double spacing) {
    int nx = (int)(w / spacing);
    int ny = (int)(h / spacing);
    int nz = (int)(d / spacing);
    double x0 = cx - w * 0.5;
    double y0 = cy - h * 0.5;
    double z0 = cz - d * 0.5;

    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                double sx = x0 + spacing * ((double)i + 0.5);
                double sy = y0 + spacing * ((double)j + 0.5);
                double sz = z0 + spacing * ((double)k + 0.5);
                sph_add_particle(sys, sx, sy, sz, 0.0, 0.0, 0.0, SPH_FLUID);
            }
        }
    }
}

static void create_water_sphere(SPHSystem *sys, double cx, double cy, double cz,
                                 double radius, double spacing) {
    double r2 = radius * radius;
    int n = (int)(2.0 * radius / spacing);
    for (int i = -n; i <= n; i++) {
        for (int j = -n; j <= n; j++) {
            for (int k = -n; k <= n; k++) {
                double x = i * spacing;
                double y = j * spacing;
                double z = k * spacing;
                if (x*x + y*y + z*z <= r2) {
                    sph_add_particle(sys, cx + x, cy + y, cz + z,
                                     0.0, 0.0, 0.0, SPH_FLUID);
                }
            }
        }
    }
}

static void init_random_velocities(SPHSystem *sys, double scale) {
    for (int i = 0; i < sys->n; i++) {
        if (sys->p[i].type != SPH_FLUID) continue;
        sys->p[i].vx = ((double)rand() / RAND_MAX - 0.5) * scale;
        sys->p[i].vy = ((double)rand() / RAND_MAX - 0.5) * scale;
        sys->p[i].vz = ((double)rand() / RAND_MAX - 0.5) * scale;
    }
}

static double compute_total_energy(const SPHSystem *sys, double g_z) {
    double KE = 0.0, PE = 0.0;
    for (int i = 0; i < sys->n; i++) {
        if (sys->p[i].type != SPH_FLUID) continue;
        double v2 = sys->p[i].vx * sys->p[i].vx
                  + sys->p[i].vy * sys->p[i].vy
                  + sys->p[i].vz * sys->p[i].vz;
        KE += 0.5 * sys->p[i].m * v2;
        PE += sys->p[i].m * g_z * sys->p[i].z;
    }
    return KE + PE;
}

static void apply_gravity(SPHSystem *sys, double dt, double g_z) {
    for (int i = 0; i < sys->n; i++) {
        if (sys->p[i].type != SPH_FLUID) continue;
        sys->p[i].vz -= g_z * dt;
    }
}

static void detect_and_count_fragments(const SPHSystem *sys, int *frag_count) {
    int n = sys->n;
    int *visited = (int *)calloc((size_t)n, sizeof(int));
    int nfrag = 0;

    for (int i = 0; i < n; i++) {
        if (sys->p[i].type != SPH_FLUID || visited[i]) continue;
        nfrag++;
        int *queue = (int *)malloc((size_t)n * sizeof(int));
        int qh = 0, qt = 0;
        queue[qt++] = i;
        visited[i] = 1;

        while (qh < qt) {
            int ci = queue[qh++];
            for (int j = 0; j < n; j++) {
                if (sys->p[j].type != SPH_FLUID || visited[j]) continue;
                double dx = sys->p[j].x - sys->p[ci].x;
                double dy = sys->p[j].y - sys->p[ci].y;
                double dz = sys->p[j].z - sys->p[ci].z;
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 < 0.04) {
                    visited[j] = 1;
                    queue[qt++] = j;
                }
            }
        }
        free(queue);
    }

    *frag_count = nfrag;
    free(visited);
}

static void write_ply(const SPHSystem *sys, const char *fname) {
    FILE *fp = NULL;
    fopen_s(&fp, fname, "w");
    if (!fp) return;

    int nout = 0;
    for (int i = 0; i < sys->n; i++)
        if (sys->p[i].type == SPH_FLUID) nout++;

    fprintf(fp, "ply\n");
    fprintf(fp, "format ascii 1.0\n");
    fprintf(fp, "element vertex %d\n", nout);
    fprintf(fp, "property float x\n");
    fprintf(fp, "property float y\n");
    fprintf(fp, "property float z\n");
    fprintf(fp, "end_header\n");

    for (int i = 0; i < sys->n; i++) {
        if (sys->p[i].type != SPH_FLUID) continue;
        fprintf(fp, "%f %f %f\n", sys->p[i].x, sys->p[i].y, sys->p[i].z);
    }
    fclose(fp);
}

int main(void) {
    srand((unsigned int)12345);

    printf("============================================\n");
    printf("  SPH Water Drop Demo\n");
    printf("  Smoothed Particle Hydrodynamics\n");
    printf("============================================\n\n");

    double h = 0.04;
    double rho0 = 1000.0;
    double k = 100.0;
    double gamma = 7.0;
    double mu = 0.5;
    SPHSystem sys;
    sph_init(&sys, 50000, h, rho0, k, gamma, mu);

    double box_size = 1.0;
    double margin = 0.02;
    sph_create_boundary_box(&sys,
        -margin, -margin, -margin,
        box_size + margin, box_size + margin, box_size + margin,
        h * 1.2);

    printf("Boundary box: [0, 1]^3 with %d boundary particles\n", sys.n);

    double drop_r = 0.08;
    double drop_cx = 0.5, drop_cy = 0.5, drop_cz = 0.8;
    create_water_sphere(&sys, drop_cx, drop_cy, drop_cz, drop_r, h * 0.9);

    int fluid_start = sys.n;

    double block_w = 0.3, block_d = 0.1, block_h = 0.05;
    create_water_block(&sys, 0.5, 0.05, 0.2, block_w, block_h, block_d, h * 0.9);

    create_water_block(&sys, 0.8, 0.03, 0.7, 0.1, 0.03, 0.05, h * 0.9);

    int n_fluid = sys.n;
    printf("Total particles: %d (fluid: %d, boundary: %d)\n",
           sys.n, n_fluid, fluid_start);

    printf("\nStarting simulation...\n\n");

    double dt = 0.0005;
    double g_z = 9.81;
    int n_steps = 2000;

    FILE *f_stats = NULL;
    fopen_s(&f_stats, "waterdrop_stats.csv", "w");
    fprintf(f_stats, "step,n_particles,kinetic_energy,potential_energy,total_energy,fragments\n");

    for (int step = 0; step <= n_steps; step++) {
        apply_gravity(&sys, dt, g_z);
        sph_step(&sys, dt);

        for (int i = 0; i < sys.n; i++) {
            if (sys->p[i].type != SPH_FLUID) continue;
            if (sys->p[i].x < 0.0) { sys->p[i].x = 0.0; sys->p[i].vx = -sys->p[i].vx * 0.5; }
            if (sys->p[i].x > box_size) { sys->p[i].x = box_size; sys->p[i].vx = -sys->p[i].vx * 0.5; }
            if (sys->p[i].y < 0.0) { sys->p[i].y = 0.0; sys->p[i].vy = -sys->p[i].vy * 0.5; }
            if (sys->p[i].y > box_size) { sys->p[i].y = box_size; sys->p[i].vy = -sys->p[i].vy * 0.5; }
            if (sys->p[i].z < 0.0) { sys->p[i].z = 0.0; sys->p[i].vz = -sys->p[i].vz * 0.5; }
            if (sys->p[i].z > box_size) { sys->p[i].z = box_size; sys->p[i].vz = -sys->p[i].vz * 0.5; }
        }

        if (step % 100 == 0) {
            double KE = 0.0, PE = 0.0;
            double z_min = 1e10, z_max = -1e10;
            for (int i = 0; i < sys.n; i++) {
                if (sys->p[i].type != SPH_FLUID) continue;
                double v2 = sys->p[i].vx * sys->p[i].vx
                          + sys->p[i].vy * sys->p[i].vy
                          + sys->p[i].vz * sys->p[i].vz;
                KE += 0.5 * sys->p[i].m * v2;
                PE += sys->p[i].m * g_z * sys->p[i].z;
                if (sys->p[i].z < z_min) z_min = sys->p[i].z;
                if (sys->p[i].z > z_max) z_max = sys->p[i].z;
            }
            int frags = 0;
            detect_and_count_fragments(&sys, &frags);
            double Etot = KE + PE;

            printf("Step %4d | KE=%.4f PE=%.4f Etot=%.4f | z:[%.3f,%.3f] frags=%d | %d particles\n",
                   step, KE, PE, Etot, z_min, z_max, frags, sys->n);

            fprintf(f_stats, "%d,%d,%f,%f,%f,%d\n",
                    step, sys->n, KE, PE, Etot, frags);

            char fname[128];
            sprintf_s(fname, sizeof(fname), "waterdrop_%06d.vtk", step);
            sph_write_vtk(&sys, fname);
        }
    }

    fclose(f_stats);
    write_ply(&sys, "waterdrop_final.ply");

    printf("\nSimulation complete.\n");
    printf("Outputs: waterdrop_stats.csv, waterdrop_*.vtk, waterdrop_final.ply\n");

    sph_free(&sys);
    return 0;
}
