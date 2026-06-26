#include "md_sim.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define M_PI 3.14159265358979323846

void md_init(MDSystem *sys, int n, double box_x, double box_y, double box_z,
             double r_cut, double skin, double dt) {
    sys->n = n;
    sys->box[0] = box_x; sys->box[1] = box_y; sys->box[2] = box_z;
    sys->box_half[0] = box_x * 0.5; sys->box_half[1] = box_y * 0.5; sys->box_half[2] = box_z * 0.5;
    sys->r_cut = r_cut;
    sys->skin = skin;
    sys->dt = dt;
    sys->ensemble = MD_NVE;
    sys->step_count = 0;
    sys->build_nlist_every = 20;
    sys->epsilon = 1.0; sys->sigma = 1.0;

    sys->target_T = 1.0;
    sys->tau_T = 1.0;
    sys->Q_hoover = 1.0;
    sys->xi_hoover = 0.0;

    sys->atoms = (Atom *)calloc((size_t)n, sizeof(Atom));
    sys->nlist = (NeighborList *)calloc((size_t)n, sizeof(NeighborList));
}

void md_free(MDSystem *sys) {
    for (int i = 0; i < sys->n; i++) free(sys->nlist[i].list);
    free(sys->nlist);
    free(sys->atoms);
    memset(sys, 0, sizeof(*sys));
}

void md_set_lj_params(MDSystem *sys, double epsilon, double sigma) {
    sys->epsilon = epsilon;
    sys->sigma = sigma;
}

void md_set_ensemble(MDSystem *sys, int ensemble, double T) {
    sys->ensemble = ensemble;
    sys->target_T = T;
}

void md_set_thermostat(MDSystem *sys, int thermo, double relax) {
    (void)thermo; (void)relax;
}

void md_apply_pbc(MDSystem *sys) {
    for (int i = 0; i < sys->n; i++) {
        for (int d = 0; d < 3; d++) {
            double *pos = &sys->atoms[i].x + d;
            double box = sys->box[d];
            while (*pos < 0.0) *pos += box;
            while (*pos >= box) *pos -= box;
        }
    }
}

double md_minimum_image(double dx, double half_box) {
    while (dx > half_box) dx -= 2.0 * half_box;
    while (dx < -half_box) dx += 2.0 * half_box;
    return dx;
}

double md_lj_potential(double r2, double eps, double sig) {
    double s2 = sig * sig / r2;
    double s6 = s2 * s2 * s2;
    double s12 = s6 * s6;
    return 4.0 * eps * (s12 - s6);
}

void md_lj_force(double r2, double dx, double dy, double dz,
                 double eps, double sig, double *fx, double *fy, double *fz) {
    double s2 = sig * sig / r2;
    double s6 = s2 * s2 * s2;
    double s12 = s6 * s6;
    double f = 24.0 * eps * (2.0 * s12 - s6) / r2;
    *fx = f * dx; *fy = f * dy; *fz = f * dz;
}

void md_compute_forces(MDSystem *sys) {
    int n = sys->n;
    double rc2 = sys->r_cut * sys->r_cut;

    for (int i = 0; i < n; i++) {
        sys->atoms[i].fx = 0.0;
        sys->atoms[i].fy = 0.0;
        sys->atoms[i].fz = 0.0;
    }

    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double dx = sys->atoms[j].x - sys->atoms[i].x;
            double dy = sys->atoms[j].y - sys->atoms[i].y;
            double dz = sys->atoms[j].z - sys->atoms[i].z;
            dx = md_minimum_image(dx, sys->box_half[0]);
            dy = md_minimum_image(dy, sys->box_half[1]);
            dz = md_minimum_image(dz, sys->box_half[2]);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2) continue;

            double fx, fy, fz;
            md_lj_force(r2, dx, dy, dz, sys->epsilon, sys->sigma, &fx, &fy, &fz);
            sys->atoms[i].fx -= fx;
            sys->atoms[i].fy -= fy;
            sys->atoms[i].fz -= fz;
            sys->atoms[j].fx += fx;
            sys->atoms[j].fy += fy;
            sys->atoms[j].fz += fz;
        }
    }
}

void md_build_neighbor_list(MDSystem *sys) {
    int n = sys->n;
    double rl2 = (sys->r_cut + sys->skin) * (sys->r_cut + sys->skin);

    for (int i = 0; i < n; i++) {
        NeighborList *nl = &sys->nlist[i];
        int cap = nl->max_neigh > 0 ? nl->max_neigh : 128;
        if (!nl->list) {
            nl->list = (int *)malloc((size_t)cap * sizeof(int));
            nl->max_neigh = cap;
        }
        nl->n_neigh = 0;

        for (int j = 0; j < n; j++) {
            if (i == j) continue;
            double dx = sys->atoms[j].x - sys->atoms[i].x;
            double dy = sys->atoms[j].y - sys->atoms[i].y;
            double dz = sys->atoms[j].z - sys->atoms[i].z;
            dx = md_minimum_image(dx, sys->box_half[0]);
            dy = md_minimum_image(dy, sys->box_half[1]);
            dz = md_minimum_image(dz, sys->box_half[2]);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < rl2) {
                if (nl->n_neigh >= cap) {
                    cap *= 2;
                    nl->list = (int *)realloc(nl->list, (size_t)cap * sizeof(int));
                    nl->max_neigh = cap;
                }
                nl->list[nl->n_neigh++] = j;
            }
        }
    }
}

int md_need_rebuild_nlist(MDSystem *sys) {
    return (sys->step_count % sys->build_nlist_every) == 0;
}

void md_velocity_verlet_step(MDSystem *sys) {
    double dt = sys->dt;
    double hdt = dt * 0.5;

    for (int i = 0; i < sys->n; i++) {
        sys->atoms[i].vx += hdt * sys->atoms[i].fx / sys->atoms[i].mass;
        sys->atoms[i].vy += hdt * sys->atoms[i].fy / sys->atoms[i].mass;
        sys->atoms[i].vz += hdt * sys->atoms[i].fz / sys->atoms[i].mass;
        sys->atoms[i].x += dt * sys->atoms[i].vx;
        sys->atoms[i].y += dt * sys->atoms[i].vy;
        sys->atoms[i].z += dt * sys->atoms[i].vz;
    }

    md_apply_pbc(sys);

    if (md_need_rebuild_nlist(sys)) md_build_neighbor_list(sys);
    md_compute_forces(sys);

    for (int i = 0; i < sys->n; i++) {
        sys->atoms[i].vx += hdt * sys->atoms[i].fx / sys->atoms[i].mass;
        sys->atoms[i].vy += hdt * sys->atoms[i].fy / sys->atoms[i].mass;
        sys->atoms[i].vz += hdt * sys->atoms[i].fz / sys->atoms[i].mass;
    }

    sys->step_count++;
}

void md_andersen_thermostat(MDSystem *sys, double T, double nu) {
    for (int i = 0; i < sys->n; i++) {
        double r = (double)rand() / (double)RAND_MAX;
        if (r < nu * sys->dt) {
            double sigma_v = sqrt(T / sys->atoms[i].mass);
            sys->atoms[i].vx = sigma_v * sqrt(-2.0 * log((double)rand() / RAND_MAX))
                               * cos(2.0 * M_PI * (double)rand() / RAND_MAX);
            sys->atoms[i].vy = sigma_v * sqrt(-2.0 * log((double)rand() / RAND_MAX))
                               * cos(2.0 * M_PI * (double)rand() / RAND_MAX);
            sys->atoms[i].vz = sigma_v * sqrt(-2.0 * log((double)rand() / RAND_MAX))
                               * cos(2.0 * M_PI * (double)rand() / RAND_MAX);
        }
    }
}

void md_berendsen_thermostat(MDSystem *sys, double T, double tau) {
    double curr_T = md_temperature(sys);
    if (curr_T < 1e-12) return;
    double lam = sqrt(1.0 + sys->dt / tau * (T / curr_T - 1.0));
    for (int i = 0; i < sys->n; i++) {
        sys->atoms[i].vx *= lam;
        sys->atoms[i].vy *= lam;
        sys->atoms[i].vz *= lam;
    }
}

void md_nose_hoover_init(MDSystem *sys, double T, double Q) {
    sys->Q_hoover = Q;
    sys->xi_hoover = 0.0;
    sys->target_T = T;
}

void md_nose_hoover_step(MDSystem *sys) {
    double Q = sys->Q_hoover;
    double T0 = sys->target_T;
    double KE = md_kinetic_energy(sys);
    int dof = 3 * sys->n;

    sys->xi_hoover += sys->dt * (2.0 * KE - dof * T0) / Q;
    double scale = exp(-sys->xi_hoover * sys->dt * 0.5);
    for (int i = 0; i < sys->n; i++) {
        sys->atoms[i].vx *= scale;
        sys->atoms[i].vy *= scale;
        sys->atoms[i].vz *= scale;
    }
    sys->xi_hoover += sys->dt * (2.0 * md_kinetic_energy(sys) - dof * T0) / Q;
}

double md_temperature(const MDSystem *sys) {
    double KE = md_kinetic_energy(sys);
    int dof = 3 * sys->n;
    return (dof > 0) ? 2.0 * KE / (double)dof : 0.0;
}

double md_kinetic_energy(const MDSystem *sys) {
    double ke = 0.0;
    for (int i = 0; i < sys->n; i++) {
        double v2 = sys->atoms[i].vx * sys->atoms[i].vx
                  + sys->atoms[i].vy * sys->atoms[i].vy
                  + sys->atoms[i].vz * sys->atoms[i].vz;
        ke += 0.5 * sys->atoms[i].mass * v2;
    }
    return ke;
}

double md_potential_energy(const MDSystem *sys) {
    return 0.0;
}

double md_total_energy(const MDSystem *sys) {
    return md_kinetic_energy(sys) + md_potential_energy(sys);
}

void md_rdf(const MDSystem *sys, double *hist, int nbins, double dr, int samples) {
    (void)samples;
    memset(hist, 0, (size_t)nbins * sizeof(double));
    int n = sys->n;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double dx = md_minimum_image(sys->atoms[j].x - sys->atoms[i].x, sys->box_half[0]);
            double dy = md_minimum_image(sys->atoms[j].y - sys->atoms[i].y, sys->box_half[1]);
            double dz = md_minimum_image(sys->atoms[j].z - sys->atoms[i].z, sys->box_half[2]);
            double r = sqrt(dx * dx + dy * dy + dz * dz);
            int bin = (int)(r / dr);
            if (bin >= 0 && bin < nbins) hist[bin] += 2.0;
        }
    }
    double rho = (double)n / (sys->box[0] * sys->box[1] * sys->box[2]);
    for (int b = 0; b < nbins; b++) {
        double r_inner = (double)b * dr;
        double r_outer = r_inner + dr;
        double V = 4.0 * M_PI / 3.0 * (r_outer * r_outer * r_outer - r_inner * r_inner * r_inner);
        hist[b] /= ((double)n * rho * V);
    }
}

void md_write_xyz(const MDSystem *sys, const char *fname, const char *comment) {
    FILE *fp = NULL;
    fopen_s(&fp, fname, "a");
    if (!fp) return;
    fprintf(fp, "%d\n%s\n", sys->n, comment);
    for (int i = 0; i < sys->n; i++) {
        fprintf(fp, "Ar %f %f %f\n", sys->atoms[i].x, sys->atoms[i].y, sys->atoms[i].z);
    }
    fclose(fp);
}
