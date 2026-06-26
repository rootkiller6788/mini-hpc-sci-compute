#include "cuda_kernel_exec.h"
#include "cuda_mem_model.h"
#include "cuda_stream_event.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/*
 * N-Body Gravitational Simulation Demo
 *
 * Computes all-pairs gravitational forces: F = G*m1*m2 / r^2
 *
 * Algorithm:
 *   For each body i:
 *     acc_i = sum_{j≠i} G * m_j * (pos_j - pos_i) / (|r|^2 + eps)^(3/2)
 *   Update velocity and position using Verlet (leapfrog) integration.
 *
 * Optimization techniques:
 *   - Tiled shared memory: load blocks of bodies into __shared__
 *   - Register accumulator per body (one thread per body)
 *   - Float4 for coalesced memory access (pos, vel stored together)
 *   - Software pipelining: compute while loading next tile
 */

#define SOFTENING       1e-9f
#define GRAVITY_CONST   6.67430e-11f
#define DT              0.016f    /* 60 fps-ish timestep */
#define TILE_BODIES     128
#define WARP_SIZE       32
#define MAX_STEPS       20

typedef struct {
    float x, y, z, m;   /* position xyz + mass */
} Body;

typedef struct {
    float x, y, z, pad;  /* velocity xyz */
} Velocity;

__global__ void nbody_kernel_tiled(
    Body     *bodies,
    Velocity *vels,
    int       n,
    int       step)
{
    extern __shared__ Body tile[];

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float ax = 0.0f, ay = 0.0f, az = 0.0f;

    float px = (i < n) ? bodies[i].x : 0.0f;
    float py = (i < n) ? bodies[i].y : 0.0f;
    float pz = (i < n) ? bodies[i].z : 0.0f;

    int num_tiles = (n + blockDim.x - 1) / blockDim.x;
    int t;

    for (t = 0; t < num_tiles; t++) {
        int tile_start = t * blockDim.x;
        int idx_in_tile = tile_start + threadIdx.x;

        if (idx_in_tile < n)
            tile[threadIdx.x] = bodies[idx_in_tile];
        else
            tile[threadIdx.x].m = 0.0f;

        __syncthreads();

        if (i < n) {
            int j;
            for (j = 0; j < blockDim.x; j++) {
                Body bj = tile[j];

                float dx = bj.x - px;
                float dy = bj.y - py;
                float dz = bj.z - pz;

                float dist_sq = dx * dx + dy * dy + dz * dz + SOFTENING;
                float inv_dist = rsqrtf(dist_sq);
                float inv_dist3 = inv_dist * inv_dist * inv_dist;

                float s = bj.m * inv_dist3;

                ax += s * dx;
                ay += s * dy;
                az += s * dz;
            }
        }

        __syncthreads();
    }

    if (i < n) {
        float vx = vels[i].x + ax * DT;
        float vy = vels[i].y + ay * DT;
        float vz = vels[i].z + az * DT;

        vels[i].x = vx;
        vels[i].y = vy;
        vels[i].z = vz;

        bodies[i].x += vx * DT;
        bodies[i].y += vy * DT;
        bodies[i].z += vz * DT;
    }
}

__global__ void nbody_naive_kernel(
    Body     *bodies,
    Velocity *vels,
    int       n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    float px = bodies[i].x;
    float py = bodies[i].y;
    float pz = bodies[i].z;

    int j;
    for (j = 0; j < n; j++) {
        float dx = bodies[j].x - px;
        float dy = bodies[j].y - py;
        float dz = bodies[j].z - pz;

        float dist_sq = dx * dx + dy * dy + dz * dz + SOFTENING;
        float inv_dist = rsqrtf(dist_sq);
        float inv_dist3 = inv_dist * inv_dist * inv_dist;

        ax += bodies[j].m * dx * inv_dist3;
        ay += bodies[j].m * dy * inv_dist3;
        az += bodies[j].m * dz * inv_dist3;
    }

    vels[i].x += ax * DT;
    vels[i].y += ay * DT;
    vels[i].z += az * DT;

    bodies[i].x += vels[i].x * DT;
    bodies[i].y += vels[i].y * DT;
    bodies[i].z += vels[i].z * DT;
}

static void init_bodies(Body *bodies, Velocity *vels, int n)
{
    int i;
    srand(12345);

    for (i = 0; i < n; i++) {
        bodies[i].x = (float)(rand() % 100000) / 10.0f;
        bodies[i].y = (float)(rand() % 100000) / 10.0f;
        bodies[i].z = (float)(rand() % 100000) / 10.0f;
        bodies[i].m = (float)(rand() % 1000 + 1) / 100.0f;

        vels[i].x = (float)(rand() % 200 - 100) / 100.0f;
        vels[i].y = (float)(rand() % 200 - 100) / 100.0f;
        vels[i].z = (float)(rand() % 200 - 100) / 100.0f;
        vels[i].pad = 0.0f;
    }
}

static float compute_energy(Body *h_bodies, Velocity *h_vels, int n)
{
    float ke = 0.0f, pe = 0.0f;
    int i, j;

    for (i = 0; i < n; i++) {
        ke += 0.5f * h_bodies[i].m *
              (h_vels[i].x * h_vels[i].x +
               h_vels[i].y * h_vels[i].y +
               h_vels[i].z * h_vels[i].z);
    }

    for (i = 0; i < n; i++) {
        for (j = i + 1; j < n; j++) {
            float dx = h_bodies[j].x - h_bodies[i].x;
            float dy = h_bodies[j].y - h_bodies[i].y;
            float dz = h_bodies[j].z - h_bodies[i].z;
            float dist = sqrtf(dx * dx + dy * dy + dz * dz + SOFTENING);

            pe -= GRAVITY_CONST * h_bodies[i].m * h_bodies[j].m / dist;
        }
    }

    return ke + pe;
}

int main(void)
{
    int n_bodies;
    int i, step;
    float ms_total_tiled = 0.0f, ms_total_naive = 0.0f;
    cudaEvent_t t_start, t_end;
    float ms;

    /* Device detection */
    {
        int dev, ngpus;
        cudaGetDeviceCount(&ngpus);
        cudaGetDevice(&dev);

        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, dev);

        printf("=== N-Body Simulation Demo ===\n");
        printf("Device: %s (CC %d.%d)\n",
               prop.name, prop.major, prop.minor);
        printf("SMs: %d, Max threads/block: %d\n",
               prop.multiProcessorCount, prop.maxThreadsPerBlock);
        printf("Shared mem/block: %zu KB\n",
               prop.sharedMemPerBlock / 1024);
    }

    {
        int block_size = 128;
        size_t smem_per_block = TILE_BODIES * sizeof(Body);

        n_bodies = 16384;

        if (smem_per_block > 48ULL * 1024ULL) {
            fprintf(stderr, "Shared memory requirement exceeds limit\n");
            return 1;
        }

        printf("\nBodies: %d\n", n_bodies);
        printf("Block size: %d\n", block_size);
        printf("Shared memory/block: %zu bytes\n", smem_per_block);
        printf("Timesteps: %d\n", MAX_STEPS);
    }

    {
        size_t body_bytes = n_bodies * sizeof(Body);
        size_t vel_bytes  = n_bodies * sizeof(Velocity);
        Body *h_bodies, *h_vels_conv;
        Velocity *h_vels;

        h_bodies = (Body*)malloc(body_bytes);
        h_vels   = (Velocity*)malloc(vel_bytes);
        h_vels_conv = (Body*)malloc(body_bytes);

        init_bodies(h_bodies, h_vels, n_bodies);

        cudaEventCreate(&t_start);
        cudaEventCreate(&t_end);

        /* ================================================================
         * Tiled kernel benchmark
         * ================================================================ */
        {
            Body     *d_bodies;
            Velocity *d_vels;
            int block_size, grid_size;
            int smem_bytes = TILE_BODIES * sizeof(Body);

            cudaMalloc(&d_bodies, body_bytes);
            cudaMalloc(&d_vels, vel_bytes);

            cudaMemcpy(d_bodies, h_bodies, body_bytes,
                       cudaMemcpyHostToDevice);
            cudaMemcpy(d_vels, h_vels, vel_bytes,
                       cudaMemcpyHostToDevice);

            block_size = TILE_BODIES;
            grid_size  = (n_bodies + block_size - 1) / block_size;

            printf("\n--- Tiled N-Body (shared memory) ---\n");

            cudaEventRecord(t_start, 0);

            for (step = 0; step < MAX_STEPS; step++) {
                nbody_kernel_tiled<<<grid_size, block_size, smem_bytes>>>(
                    d_bodies, d_vels, n_bodies, step);
            }

            cudaEventRecord(t_end, 0);
            cudaEventSynchronize(t_end);
            cudaEventElapsedTime(&ms, t_start, t_end);
            ms_total_tiled = ms;

            printf("  Time: %.3f ms (%.3f ms/step)\n",
                   ms, ms / MAX_STEPS);

            cudaMemcpy(h_bodies, d_bodies, body_bytes,
                       cudaMemcpyDeviceToHost);
            cudaMemcpy(h_vels, d_vels, vel_bytes,
                       cudaMemcpyDeviceToHost);

            {
                float energy = compute_energy(h_bodies, h_vels, n_bodies);
                printf("  Final energy: %e\n", energy);
            }

            cudaFree(d_bodies);
            cudaFree(d_vels);
        }

        /* ================================================================
         * Naive kernel comparison
         * ================================================================ */
        {
            Body     *d_bodies;
            Velocity *d_vels;
            int block_size, grid_size;

            init_bodies(h_bodies, h_vels, n_bodies);

            cudaMalloc(&d_bodies, body_bytes);
            cudaMalloc(&d_vels, vel_bytes);

            cudaMemcpy(d_bodies, h_bodies, body_bytes,
                       cudaMemcpyHostToDevice);
            cudaMemcpy(d_vels, h_vels, vel_bytes,
                       cudaMemcpyHostToDevice);

            block_size = 256;
            grid_size  = (n_bodies + block_size - 1) / block_size;

            printf("\n--- Naive N-Body (global memory) ---\n");

            cudaEventRecord(t_start, 0);

            for (step = 0; step < MAX_STEPS; step++) {
                nbody_naive_kernel<<<grid_size, block_size>>>(
                    d_bodies, d_vels, n_bodies);
            }

            cudaEventRecord(t_end, 0);
            cudaEventSynchronize(t_end);
            cudaEventElapsedTime(&ms, t_start, t_end);
            ms_total_naive = ms;

            printf("  Time: %.3f ms (%.3f ms/step)\n",
                   ms, ms / MAX_STEPS);

            cudaFree(d_bodies);
            cudaFree(d_vels);
        }

        printf("\n--- Comparison ---\n");
        printf("Tiled:  %.3f ms\n", ms_total_tiled);
        printf("Naive:  %.3f ms\n", ms_total_naive);
        printf("Speedup: %.2fx\n",
               ms_total_naive / ms_total_tiled);

        {
            int block = 128;
            int grid = (n_bodies + block - 1) / block;
            long long interactions = (long long)n_bodies * n_bodies;
            float sec = ms_total_tiled / 1000.0f;
            float gflops = (float)(interactions * MAX_STEPS * 20) /
                           sec / 1e9f;

            printf("\nEstimated: %.2f GFLOP/s\n", gflops);

            printf("\nLaunch config: grid=%d block=%d for %d bodies\n",
                   grid, block, n_bodies);

            occupancy_info((const void*)nbody_kernel_tiled,
                           block, TILE_BODIES * (int)sizeof(Body), 0);
        }

        cudaEventDestroy(t_start);
        cudaEventDestroy(t_end);

        free(h_bodies);
        free(h_vels);
        free(h_vels_conv);
    }

    return 0;
}
