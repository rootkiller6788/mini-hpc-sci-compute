# Usage Guide — mini-physics-simulation

## Building

```
make all          # Build all examples and demos
make example_md   # Build only MD example
make clean        # Remove build artifacts
```

Requires: C99 compiler (gcc/clang/MSVC), math library (-lm).

## N-Body Simulation

### API
```c
#include "nbody_sim.h"

NBodySys sys;
nbody_init(&sys, 1000, 1.0, 0.05);   // 1000 particles, G=1, softening=0.05
nbody_set_method(&sys, NBODY_BARNES_HUT);

// Set initial conditions for each particle
for (int i = 0; i < sys.n; i++) {
    sys.p[i].pos = ...;
    sys.p[i].vel = ...;
    sys.p[i].m   = ...;
}

for (int step = 0; step < N; step++) {
    nbody_barnes_hut(&sys, dt, 0.7);  // theta=0.7
}

nbody_free(&sys);
```

### Methods
- `NBODY_DIRECT_SUM` — O(N²) pairwise, N < 1000
- `NBODY_BARNES_HUT` — O(N log N) with octree, N < 10⁶
- `NBODY_PM` — particle-mesh, N < 10⁸
- `NBODY_P3M` — PM + short-range direct

## CFD (Lattice Boltzmann)

### API
```c
#include "cfd_sim.h"

LBMGrid g;
lbm_init(&g, 400, 100, 0.6, 1.0, 1.0);
lbm_set_bc(&g, 0, LBM_BC_BOUNCE_BACK);   // bottom wall
lbm_set_bc(&g, 1, LBM_BC_BOUNCE_BACK);   // top wall
lbm_set_bc(&g, 2, LBM_BC_PERIODIC);       // left periodic
lbm_set_bc(&g, 3, LBM_BC_PERIODIC);       // right periodic

lbm_init_equilibrium(&g, 1.0, 0.05, 0.0); // rho=1, u=0.05, v=0

for (int step = 0; step < N; step++) {
    lbm_step(&g);
}
lbm_output_vtk(&g, "flow", 0);
lbm_free(&g);
```

### Setting Reynolds Number
```c
lbm_set_tau_from_Re(&g, 100.0, 0.05, 16.0);  // Re=100, u_char=0.05, L_char=16
```

## Molecular Dynamics

### API
```c
#include "md_sim.h"

MDSystem sys;
md_init(&sys, 216, 7.0, 7.0, 7.0, 2.5, 0.3, 0.001);
md_set_lj_params(&sys, 1.0, 1.0);
md_set_ensemble(&sys, MD_NVT, 1.0);

// Initialize positions and velocities
for (int i = 0; i < sys.n; i++) {
    sys.atoms[i].x = ...;
    sys.atoms[i].vx = ...;
    sys.atoms[i].mass = 1.0;
}

md_build_neighbor_list(&sys);

for (int step = 0; step < N; step++) {
    md_velocity_verlet_step(&sys);
    md_berendsen_thermostat(&sys, 1.0, 1.0);  // optional thermostat
}

double T = md_temperature(&sys);
md_write_xyz(&sys, "output.xyz", "final config");
md_free(&sys);
```

### RDF Computation
```c
double hist[100];
md_rdf(&sys, hist, 100, 0.05, 10);  // 100 bins, dr=0.05, average 10 samples
```

## Smoothed Particle Hydrodynamics

### API
```c
#include "sph_method.h"

SPHSystem sys;
sph_init(&sys, 50000, 0.04, 1000.0, 100.0, 7.0, 0.5);

// Add fluid particles
sph_add_particle(&sys, 0.5, 0.5, 0.8, 0.0, 0.0, 0.0, SPH_FLUID);

// Add boundary box
sph_create_boundary_box(&sys, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.04);

for (int step = 0; step < N; step++) {
    sph_step(&sys, dt);  // dt ~ 0.0005 for stability
}
sph_write_vtk(&sys, "output.vtk");
sph_free(&sys);
```

### Time Step (CFL)
```
dt = min(0.25 * h / cs, 0.125 * h² / ν)
```
where cs = sqrt(k * gamma / rho0).

## Climate Model

### API
```c
#include "climate_model.h"

SWEModel m;
swe_init(&m, 200, 100, 1.0, 1.0, 0.01, 9.81, 1e-4, 1e-11);
swe_set_gaussian_bump(&m, 100.0, 50.0, 0.1, 10.0);  // initial perturbation

for (int step = 0; step < N; step++) {
    swe_step(&m);
}
swe_output_vtk(&m, "swe", 0);
swe_free(&m);
```

### Radiation Model
```c
RadModel r;
rad_init(&r, 180, 360, 1361.0, 3600.0);
rad_compute_insolation(&r, 180.0);  // day 180 (solstice)
rad_compute_longwave(&r);
rad_energy_balance(&r);
rad_free(&r);
```

## Running Examples

```bash
./example_nbody      # N-body: 500 particles, Barnes-Hut
./example_cfd        # CFD: cylinder flow, Re=100
./example_md         # MD: 216 Ar atoms, NVT

./demo_galaxy        # Galaxy: 15000 particles (bulge+disk+halo)
./demo_water_drop    # SPH: water drop in box

# View outputs with ParaView or VisIt
paraview galaxy_000000.vtk
paraview waterdrop_000000.vtk
```

## Output Formats

- **VTK (.vtk)**: ParaView, VisIt — 3D visualization
- **PLY (.ply)**: Blender, MeshLab — point cloud
- **XYZ (.xyz)**: VMD, Ovito — molecular visualization
- **CSV (.csv)**: spreadsheet, plotting — statistics
