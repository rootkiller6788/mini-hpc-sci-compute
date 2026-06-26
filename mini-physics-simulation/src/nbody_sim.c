#include "nbody_sim.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

Vec3 vec3_add(Vec3 a, Vec3 b) {
    Vec3 r = {a.x + b.x, a.y + b.y, a.z + b.z};
    return r;
}

Vec3 vec3_sub(Vec3 a, Vec3 b) {
    Vec3 r = {a.x - b.x, a.y - b.y, a.z - b.z};
    return r;
}

Vec3 vec3_scale(Vec3 a, double s) {
    Vec3 r = {a.x * s, a.y * s, a.z * s};
    return r;
}

double vec3_len(Vec3 a) {
    return sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

double vec3_dist(Vec3 a, Vec3 b) {
    double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return sqrt(dx * dx + dy * dy + dz * dz);
}

void nbody_init(NBodySys *sys, int n, double G, double soften) {
    sys->n = n;
    sys->G = G;
    sys->softening = soften;
    sys->method = NBODY_DIRECT_SUM;
    sys->p = (Particle *)calloc((size_t)n, sizeof(Particle));
}

void nbody_free(NBodySys *sys) {
    free(sys->p);
    sys->p = NULL;
    sys->n = 0;
}

void nbody_set_method(NBodySys *sys, int method) {
    sys->method = method;
}

void nbody_direct_sum(NBodySys *sys, double dt) {
    int n = sys->n;
    double G = sys->G;
    double eps2 = sys->softening * sys->softening;

    for (int i = 0; i < n; i++) {
        sys->p[i].acc.x = 0.0;
        sys->p[i].acc.y = 0.0;
        sys->p[i].acc.z = 0.0;
    }

    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double dx = sys->p[j].pos.x - sys->p[i].pos.x;
            double dy = sys->p[j].pos.y - sys->p[i].pos.y;
            double dz = sys->p[j].pos.z - sys->p[i].pos.z;
            double r2 = dx * dx + dy * dy + dz * dz + eps2;
            double r = sqrt(r2);
            double r3_inv = 1.0 / (r2 * r);

            double fx = G * dx * r3_inv;
            double fy = G * dy * r3_inv;
            double fz = G * dz * r3_inv;

            sys->p[i].acc.x += fx * sys->p[j].m;
            sys->p[i].acc.y += fy * sys->p[j].m;
            sys->p[i].acc.z += fz * sys->p[j].m;

            sys->p[j].acc.x -= fx * sys->p[i].m;
            sys->p[j].acc.y -= fy * sys->p[i].m;
            sys->p[j].acc.z -= fz * sys->p[i].m;
        }
    }

    for (int i = 0; i < n; i++) {
        sys->p[i].vel.x += sys->p[i].acc.x * dt;
        sys->p[i].vel.y += sys->p[i].acc.y * dt;
        sys->p[i].vel.z += sys->p[i].acc.z * dt;
        sys->p[i].pos.x += sys->p[i].vel.x * dt;
        sys->p[i].pos.y += sys->p[i].vel.y * dt;
        sys->p[i].pos.z += sys->p[i].vel.z * dt;
    }
}

void nbody_verlet(NBodySys *sys, double dt) {
    int n = sys->n;

    for (int i = 0; i < n; i++) {
        sys->p[i].pos.x += sys->p[i].vel.x * dt + 0.5 * sys->p[i].acc.x * dt * dt;
        sys->p[i].pos.y += sys->p[i].vel.y * dt + 0.5 * sys->p[i].acc.y * dt * dt;
        sys->p[i].pos.z += sys->p[i].vel.z * dt + 0.5 * sys->p[i].acc.z * dt * dt;
    }

    Vec3 *a_old = (Vec3 *)malloc((size_t)n * sizeof(Vec3));
    for (int i = 0; i < n; i++) a_old[i] = sys->p[i].acc;
    nbody_direct_sum(sys, 0.0);

    for (int i = 0; i < n; i++) {
        sys->p[i].vel.x += 0.5 * (a_old[i].x + sys->p[i].acc.x) * dt;
        sys->p[i].vel.y += 0.5 * (a_old[i].y + sys->p[i].acc.y) * dt;
        sys->p[i].vel.z += 0.5 * (a_old[i].z + sys->p[i].acc.z) * dt;
    }
    free(a_old);
}

static OctreeNode *octree_node_create(Vec3 center, double size) {
    OctreeNode *n = (OctreeNode *)calloc(1, sizeof(OctreeNode));
    n->center = center;
    n->size = size;
    n->leaf = 1;
    n->mass = 0.0;
    n->center.x = 0.0; n->center.y = 0.0; n->center.z = 0.0;
    n->center = center;
    return n;
}

int octree_which_child(OctreeNode *node, Vec3 pos) {
    int idx = 0;
    if (pos.x > node->center.x) idx |= 1;
    if (pos.y > node->center.y) idx |= 2;
    if (pos.z > node->center.z) idx |= 4;
    return idx;
}

void octree_insert(OctreeNode *node, Particle p) {
    if (node->mass == 0.0 && node->leaf) {
        node->center.x = p.pos.x;
        node->center.y = p.pos.y;
        node->center.z = p.pos.z;
        node->mass = p.m;
        return;
    }

    Vec3 old_pos = {node->center.x, node->center.y, node->center.z};
    double old_mass = node->mass;

    if (node->leaf) {
        for (int i = 0; i < 8; i++) {
            double sz = node->size * 0.5;
            double cx = node->center.x + ((i & 1) ? sz : -sz) * 0.5;
            double cy = node->center.y + ((i & 2) ? sz : -sz) * 0.5;
            double cz = node->center.z + ((i & 4) ? sz : -sz) * 0.5;
            Vec3 cc = {cx, cy, cz};
            node->children[i] = octree_node_create(cc, sz);
        }
        node->leaf = 0;

        Particle old_p;
        old_p.pos.x = old_pos.x; old_p.pos.y = old_pos.y; old_p.pos.z = old_pos.z;
        old_p.m = old_mass;
        int ci = octree_which_child(node, old_pos);
        octree_insert(node->children[ci], old_p);
    }

    int ci = octree_which_child(node, p.pos);
    octree_insert(node->children[ci], p);

    node->mass += p.m;
    double inv_m = 1.0 / node->mass;
    node->center.x = (node->center.x * (node->mass - p.m) + p.pos.x * p.m) * inv_m;
    node->center.y = (node->center.y * (node->mass - p.m) + p.pos.y * p.m) * inv_m;
    node->center.z = (node->center.z * (node->mass - p.m) + p.pos.z * p.m) * inv_m;
}

OctreeNode *octree_build(Particle *p, int n, Vec3 center, double size) {
    OctreeNode *root = octree_node_create(center, size);
    for (int i = 0; i < n; i++) {
        octree_insert(root, p[i]);
    }
    return root;
}

void octree_free(OctreeNode *node) {
    if (!node) return;
    if (!node->leaf) {
        for (int i = 0; i < 8; i++) octree_free(node->children[i]);
    }
    free(node);
}

void octree_accel(OctreeNode *node, Particle *p, double G, double soften, double theta) {
    if (!node || node->mass == 0.0) return;

    double dx = node->center.x - p->pos.x;
    double dy = node->center.y - p->pos.y;
    double dz = node->center.z - p->pos.z;
    double d = sqrt(dx * dx + dy * dy + dz * dz);

    if (node->leaf || (node->size / (d + soften) < theta)) {
        double eps2 = soften * soften;
        double r2 = dx * dx + dy * dy + dz * dz + eps2;
        double r = sqrt(r2);
        double r3_inv = 1.0 / (r2 * r);
        double scale = G * node->mass * r3_inv;
        p->acc.x += scale * dx;
        p->acc.y += scale * dy;
        p->acc.z += scale * dz;
        return;
    }

    if (!node->leaf) {
        for (int i = 0; i < 8; i++) {
            octree_accel(node->children[i], p, G, soften, theta);
        }
    }
}

void octree_compute_mass(OctreeNode *node) {
    if (!node || node->leaf) return;
    node->mass = 0.0;
    node->center.x = 0.0; node->center.y = 0.0; node->center.z = 0.0;
    for (int i = 0; i < 8; i++) {
        OctreeNode *ch = node->children[i];
        if (!ch || ch->mass == 0.0) continue;
        octree_compute_mass(ch);
        double total = node->mass + ch->mass;
        if (total > 0.0) {
            node->center.x = (node->center.x * node->mass + ch->center.x * ch->mass) / total;
            node->center.y = (node->center.y * node->mass + ch->center.y * ch->mass) / total;
            node->center.z = (node->center.z * node->mass + ch->center.z * ch->mass) / total;
        }
        node->mass = total;
    }
}

void nbody_barnes_hut(NBodySys *sys, double dt, double theta) {
    int n = sys->n;

    double xmin = sys->p[0].pos.x, xmax = xmin;
    double ymin = sys->p[0].pos.y, ymax = ymin;
    double zmin = sys->p[0].pos.z, zmax = zmin;
    for (int i = 1; i < n; i++) {
        if (sys->p[i].pos.x < xmin) xmin = sys->p[i].pos.x;
        if (sys->p[i].pos.x > xmax) xmax = sys->p[i].pos.x;
        if (sys->p[i].pos.y < ymin) ymin = sys->p[i].pos.y;
        if (sys->p[i].pos.y > ymax) ymax = sys->p[i].pos.y;
        if (sys->p[i].pos.z < zmin) zmin = sys->p[i].pos.z;
        if (sys->p[i].pos.z > zmax) zmax = sys->p[i].pos.z;
    }
    double s = xmax - xmin;
    if (ymax - ymin > s) s = ymax - ymin;
    if (zmax - zmin > s) s = zmax - zmin;
    s *= 1.1;

    Vec3 c = {(xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5};
    OctreeNode *root = octree_build(sys->p, n, c, s);
    octree_compute_mass(root);

    for (int i = 0; i < n; i++) {
        sys->p[i].acc.x = 0.0;
        sys->p[i].acc.y = 0.0;
        sys->p[i].acc.z = 0.0;
        octree_accel(root, &sys->p[i], sys->G, sys->softening, theta);
    }

    for (int i = 0; i < n; i++) {
        sys->p[i].vel.x += sys->p[i].acc.x * dt;
        sys->p[i].vel.y += sys->p[i].acc.y * dt;
        sys->p[i].vel.z += sys->p[i].acc.z * dt;
        sys->p[i].pos.x += sys->p[i].vel.x * dt;
        sys->p[i].pos.y += sys->p[i].vel.y * dt;
        sys->p[i].pos.z += sys->p[i].vel.z * dt;
    }

    octree_free(root);
}

void pm_assign_cic(Particle *p, int n, PMGrid *grid) {
    memset(grid->rho, 0, (size_t)(grid->nx * grid->ny * grid->nz) * sizeof(double));
    double idx = 1.0 / grid->dx;
    for (int i = 0; i < n; i++) {
        double x = p[i].pos.x * idx + grid->nx * 0.5;
        double y = p[i].pos.y * idx + grid->ny * 0.5;
        double z = p[i].pos.z * idx + grid->nz * 0.5;
        int ix = (int)floor(x), iy = (int)floor(y), iz = (int)floor(z);
        double fx = x - ix, fy = y - iy, fz = z - iz;
        for (int dzv = 0; dzv < 2; dzv++) {
            int iz2 = iz + dzv;
            if (iz2 < 0 || iz2 >= grid->nz) continue;
            double wz = (dzv == 0) ? (1.0 - fz) : fz;
            for (int dyv = 0; dyv < 2; dyv++) {
                int iy2 = iy + dyv;
                if (iy2 < 0 || iy2 >= grid->ny) continue;
                double wy = (dyv == 0) ? (1.0 - fy) : fy;
                for (int dxv = 0; dxv < 2; dxv++) {
                    int ix2 = ix + dxv;
                    if (ix2 < 0 || ix2 >= grid->nx) continue;
                    double wx = (dxv == 0) ? (1.0 - fx) : fx;
                    grid->rho[(size_t)iz2 * grid->ny * grid->nx +
                              (size_t)iy2 * grid->nx + (size_t)ix2] += p[i].m * wx * wy * wz;
                }
            }
        }
    }
}

void pm_solve_poisson(PMGrid *grid, double G) {
    int nx = grid->nx, ny = grid->ny, nz = grid->nz;
    double dx2 = grid->dx * grid->dx;
    double tol = 1e-6;
    for (int iter = 0; iter < 1000; iter++) {
        double err = 0.0;
        for (int k = 1; k < nz - 1; k++) {
            for (int j = 1; j < ny - 1; j++) {
                for (int i = 1; i < nx - 1; i++) {
                    size_t idx = (size_t)k * ny * nx + (size_t)j * nx + i;
                    double new_phi = (grid->phi[idx - 1] + grid->phi[idx + 1]
                                    + grid->phi[idx - nx] + grid->phi[idx + nx]
                                    + grid->phi[idx - nx*ny] + grid->phi[idx + nx*ny]
                                    - 4.0 * 3.141592653589793 * G * grid->rho[idx] * dx2) / 6.0;
                    double diff = new_phi - grid->phi[idx];
                    err += diff * diff;
                    grid->phi[idx] = new_phi;
                }
            }
        }
        if (sqrt(err) < tol) break;
    }
}

void pm_interpolate_force(Particle *p, int n, PMGrid *grid) {
    double idx = 1.0 / grid->dx;
    for (int i = 0; i < n; i++) {
        double x = p[i].pos.x * idx + grid->nx * 0.5;
        double y = p[i].pos.y * idx + grid->ny * 0.5;
        double z = p[i].pos.z * idx + grid->nz * 0.5;
        int ix = (int)floor(x), iy = (int)floor(y), iz = (int)floor(z);
        double fx = x - ix, fy = y - iy, fz = z - iz;

        double ax = 0.0, ay = 0.0, az = 0.0;
        for (int dzv = 0; dzv < 2; dzv++) {
            int iz2 = iz + dzv;
            if (iz2 < 1 || iz2 >= grid->nz - 1) continue;
            double wz = (dzv == 0) ? (1.0 - fz) : fz;
            for (int dyv = 0; dyv < 2; dyv++) {
                int iy2 = iy + dyv;
                if (iy2 < 1 || iy2 >= grid->ny - 1) continue;
                double wy = (dyv == 0) ? (1.0 - fy) : fy;
                for (int dxv = 0; dxv < 2; dxv++) {
                    int ix2 = ix + dxv;
                    if (ix2 < 1 || ix2 >= grid->nx - 1) continue;
                    double wx = (dxv == 0) ? (1.0 - fx) : fx;
                    size_t idx2 = (size_t)iz2 * grid->ny * grid->nx +
                                  (size_t)iy2 * grid->nx + (size_t)ix2;
                    double w = wx * wy * wz * idx;
                    ax -= w * (grid->phi[idx2 + 1] - grid->phi[idx2 - 1]) * 0.5;
                    ay -= w * (grid->phi[idx2 + grid->nx] - grid->phi[idx2 - grid->nx]) * 0.5;
                    az -= w * (grid->phi[idx2 + grid->nx*grid->ny] - grid->phi[idx2 - grid->nx*grid->ny]) * 0.5;
                }
            }
        }
        p[i].acc.x = ax;
        p[i].acc.y = ay;
        p[i].acc.z = az;
    }
}

void nbody_pm_step(NBodySys *sys, double dt, int nx, int ny, int nz) {
    PMGrid grid;
    grid.nx = nx; grid.ny = ny; grid.nz = nz; grid.dx = 2.0 / nx;
    size_t ncell = (size_t)nx * ny * nz;
    grid.rho = (double *)calloc(ncell, sizeof(double));
    grid.phi = (double *)calloc(ncell, sizeof(double));

    pm_assign_cic(sys->p, sys->n, &grid);
    pm_solve_poisson(&grid, sys->G);
    pm_interpolate_force(sys->p, sys->n, &grid);

    for (int i = 0; i < sys->n; i++) {
        sys->p[i].vel.x += sys->p[i].acc.x * dt;
        sys->p[i].vel.y += sys->p[i].acc.y * dt;
        sys->p[i].vel.z += sys->p[i].acc.z * dt;
        sys->p[i].pos.x += sys->p[i].vel.x * dt;
        sys->p[i].pos.y += sys->p[i].vel.y * dt;
        sys->p[i].pos.z += sys->p[i].vel.z * dt;
    }

    free(grid.rho); free(grid.phi);
}

void nbody_p3m_step(NBodySys *sys, double dt, int nx, int ny, int nz, double r_short) {
    nbody_pm_step(sys, dt, nx, ny, nz);

    double G = sys->G, eps2 = sys->softening * sys->softening;
    double r_s2 = r_short * r_short;

    for (int i = 0; i < sys->n; i++) {
        for (int j = i + 1; j < sys->n; j++) {
            double dx = sys->p[j].pos.x - sys->p[i].pos.x;
            double dy = sys->p[j].pos.y - sys->p[i].pos.y;
            double dz = sys->p[j].pos.z - sys->p[i].pos.z;
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > r_s2) continue;
            r2 += eps2;
            double r = sqrt(r2);
            double r3_inv = 1.0 / (r2 * r);
            double s = 1.0 - exp(-r2 / r_s2);
            double scale = G * r3_inv * s;

            sys->p[i].acc.x += scale * dx * sys->p[j].m;
            sys->p[i].acc.y += scale * dy * sys->p[j].m;
            sys->p[i].acc.z += scale * dz * sys->p[j].m;
            sys->p[j].acc.x -= scale * dx * sys->p[i].m;
            sys->p[j].acc.y -= scale * dy * sys->p[i].m;
            sys->p[j].acc.z -= scale * dz * sys->p[i].m;
        }
    }
}
