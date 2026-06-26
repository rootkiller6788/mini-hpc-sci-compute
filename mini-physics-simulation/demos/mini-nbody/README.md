# mini-nbody — N-Body Gravity Simulation

Gravitational N-body solver with multiple force-computation backends: direct
O(N²) summation, Barnes-Hut octree, Particle-Mesh with FFT, and the hybrid
P³M method. Targets particle counts from 10³ to 10⁷ on a single workstation.

---

## Physics Model

### Newtonian Gravity

```
F_ij = G * m_i * m_j * (r_j - r_i) / (|r_j - r_i|² + ε²)^(3/2)
```

- `G` — gravitational constant (rescaled for simulation units)
- `ε` — Plummer softening length, suppresses divergence at r → 0
- `m_i`, `m_j` — particle masses (can vary across species)

Acceleration on particle _i_ by superposition:

```
a_i = Σ_j≠i G * m_j * r_ij / (r_ij² + ε²)^(3/2)
```

### Units & Scaling

Simulation uses dimensionless code units. Physical → code mapping:

| Quantity   | Physical              | Code                |
|------------|-----------------------|---------------------|
| Length     | L_phys                | L = L_phys / r0     |
| Mass       | M_phys                | m = M_phys / M0     |
| Time       | T_phys                | t = T_phys / t0     |
| Velocity   | v_phys                | v = v_phys * t0/r0  |

With `G = 1` in code units. Typical galaxy scale: `r0 = 1 kpc`, `M0 = 10^11 M_sun`,
`t0 ≈ 4.7 Myr`, giving `v = 1 → 208 km/s`.

### Gravitational Softening

Point masses are "smoothed" with a Plummer sphere kernel to avoid artificial
two-body scattering:

```
φ(r) = -G m / sqrt(r² + ε²)
```

The optimal softening for N particles in a cube of side L:

```
ε_opt ≈ L / N^(0.28)   (empirical, from Power et al. 2003)
```

Too small: unphysical collisional relaxation. Too large: washes out substructure.
Typical range `ε = 0.01–0.1` in code units.

### Time Integration

Leapfrog (kick-drift-kick) symplectic integrator:

```
v^(n+½) = v^n + a^n * Δt/2          // kick
x^(n+1) = x^n + v^(n+½) * Δt       // drift
compute a^(n+1)
v^(n+1) = v^(n+½) + a^(n+1) * Δt/2 // kick
```

Symplectic: phase-space volume conserved exactly. Energy error bounded, no
long-term drift (unlike RK4). Equivalent to Velocity Verlet.

Adaptive time step via acceleration criterion:

```
Δt = η * min_i sqrt(ε / |a_i|)      η ≈ 0.1–0.2
```

---

## Method 1: Direct Summation — O(N²)

### Algorithm

```
direct_sum(sys, acc):
    for i = 0..N-1:
        acc[i] = 0
        for j = 0..N-1, j ≠ i:
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            dz = z[i] - z[j]
            r2 = dx*dx + dy*dy + dz*dz + ε²
            r_inv = 1 / sqrt(r2)
            f = G * m[j] * r_inv^3
            acc[i] += f * (dx, dy, dz)
```

### Optimizations

- **Loop tiling**: cache-block in j-dimension (block size ≈ L2/48 bytes)
- **SIMD vectorization**: SSE/AVX2 on 4 doubles, 4-fold throughput
- **OpenMP**: `#pragma omp parallel for collapse(1) schedule(guided)`
- **Mass pre-factor**: `G*m[j]` precomputed, halving inner-loop multiplies
- **Symmetry**: `F_ij = -F_ji`, saves factor of 2 (watch race conditions)

### When to Use

N < 1000. Beyond that, use Barnes-Hut or PM.

---

## Method 2: Barnes-Hut Octree — O(N log N)

### Data Structure

Octree: recursive spatial subdivision. Each node stores:

```
struct OctNode {
    Vec3  com;       // center of mass
    double mass;     // total mass
    double size;     // physical side length
    Vec3  min, max;  // bounding box
    OctNode *child[8];
    int    first_p;  // first particle index (leaf only)
    int    np;       // number of particles in node
};
```

### Tree Construction

1. Compute bounding box of all particles
2. Insert particles one by one: descend to leaf, subdivide if occupancy > 1
3. After insertion, bottom-up pass: compute `com = Σ m_i * r_i / M`, `M = Σ m_i`

Construction cost: O(N log N) balanced, O(N²) pathological (e.g. all particles
near a plane). Pathological cases are mitigated by always subdividing the
longest axis.

### Force Computation

For each particle, traverse tree:

```
node_force(node, p, acc, theta):
    r = |p.pos - node.com|
    if node.np == 0: return
    if node.size / r < theta:                  // far-field criterion
        acc += G * node.mass / (r² + ε²)^(3/2) * (node.com - p.pos)
        return                                  // accept approximation
    if node is leaf:
        for each particle in node:
            direct_force(p, particle, acc)
    else:
        for child in node.child[0..7]:
            node_force(child, p, acc, theta)
```

### Opening Angle θ

Controls accuracy-speed tradeoff:

| θ    | Error  | Speed     |
|------|--------|-----------|
| 0.0  | exact  | O(N²)     |
| 0.3  | 0.01%  | fastest   |
| 0.5  | 0.1%   | fast      |
| 0.7  | 1%     | moderate  |
| 1.0  | 5%     | slow-ish  |

θ = 0 is exact (every interaction direct); θ → ∞ uses only the root node
(extremely fast but wrong). Recommended default: θ = 0.5–0.7.

The error scaling with θ is ~θ² for well-separated regions and ~θ³ for
isotropic distributions. Dark matter halos (cored) tolerate θ = 0.7; thin
disks require θ ≤ 0.4.

### Multipole Expansion

Standard Barnes-Hut uses monopole (COM) only. Quadrupole extension for
higher accuracy at same θ:

```
Φ_Q(r) = Φ_mono(r) + (1/2) Σ Q_ij * (3r_i r_j - r²δ_ij) / r⁵
```

where `Q_ij = Σ m_k * (3 x_k,i x_k,j - r_k² δ_ij)` is the quadrupole tensor.
Quadrupole adds 9 doubles per node (+80% memory), reduces error ~3× for
disk geometries.

### GPU Offloading

Tree traversal is irregular and usually runs on CPU. The **leaf-particle
direct interactions** can be GPU-accelerated:

```
// After tree walk identifies close groups, batch them:
gpu_direct_nbody(leaf_particles, target_particles, acc)
```

CUDA kernel: one thread per target particle, loop over leaf particles.
For 10⁶ particles with θ = 0.5, ~5% of interactions are direct —
manageable on GPU.

Full GPU Barnes-Hut requires:
1. Recursive tree built on CPU (or parallel construction on GPU)
2. Morton-code sorting for warp-coherent traversal
3. Shared memory stack for each thread block's traversal path

---

## Method 3: Particle-Mesh (PM) — O(N_g log N_g)

### Overview

1. **Mass Assignment**: project particle masses onto a 3D grid
2. **Potential Solve**: ∇²φ = 4πGρ using FFT
3. **Force Interpolation**: read back forces at particle positions

Cost dominated by FFT: O(N_g log N_g) where N_g = cells per side.

### Cloud-in-Cell (CIC) Interpolation

First-order assignment. For a particle at (x, y, z) in cell (i, j, k) with
fractional offsets (fx, fy, fz):

```
w_000 = (1-fx) * (1-fy) * (1-fz)
w_100 =    fx  * (1-fy) * (1-fz)
... (8 weights, weight to 8 vertices)
ρ[i_x][i_y][i_z] += m * w_xyz
```

Second-order Triangular-Shaped Cloud (TSC) available for smoother
representation; uses 27 cell assignments per particle.

### Poisson Solver via FFT

In Fourier space, Poisson equation becomes algebraic:

```
φ_k = -4πG * ρ_k / k²
```

where `k² = kx² + ky² + kz²`. Procedure:

1. FFT ρ → ρ_hat (in-place, real-to-complex)
2. Multiply each mode by Green's function G_k = -1/(kx² + ky² + kz²)
3. Zero-division handling: `G_0 = 0` (mean potential set to zero)
4. Inverse FFT → φ(x)
5. Finite difference ∇φ → acceleration field on grid
6. CIC interpolation grid → particle positions

Requires FFTW3 (or equivalent). Grid size must be powers of 2 for speed.

### PM Limitations

- Force resolution ~2× grid spacing
- Adaptive refinement not available
- Isolated boundary conditions need zero-padding (2× grid cost)

---

## Method 4: P³M — Hybrid Particle-Particle Particle-Mesh

Combines PM for long-range forces with direct summation for close pairs.

### Algorithm

```
p3m_step(sys):
    // Step 1: PM forces on grid
    pm_mass_assignment(sys, rho)
    pm_fft_solve(rho, phi)
    pm_force_interpolation(sys, acc_pm)

    // Step 2: Direct short-range correction
    for i in 0..N-1:
        for j in neighbor_list[i]:
            dx = r_i - r_j
            r = |dx|
            if r < r_cut:
                // subtract PM force at this separation
                acc_corr = direct_force(i, j) - pm_kernel_force(dx)
                acc[i] += acc_corr

    // Step 3: velocity Verlet with combined accelerations
    verlet_step(sys, acc_pm + acc_corr)
```

### Short-Range Correction

The PM method underestimates forces at separations < 2–3 grid cells. P³M
corrects by:

1. Compute the exact pairwise force `F_dir(dx)`
2. Compute the force the PM grid _would_ give for the same separation
   `F_pm(dx)` (by numerically differentiating the Green's function)
3. Apply `F_corr = F_dir - F_pm` for all pairs within cutoff `r_cut`

The correction is pre-tabulated as a lookup table `F_corr(r)` for efficiency.

### Chaining Mesh

For a grid spacing `h = L/N_g`, the optimal cutoff is:

```
r_cut ≈ 2.5 h  to  3.5 h
```

Smaller cutoff: more residual PM error. Larger cutoff: many more pairwise
neighbors (scales as r_cut³).

### Memory for Neighbor Lists

For N = 10⁷ particles and r_cut = 3h, expect ~50–200 neighbors per particle.
With 32-bit indices, neighbor list requires ~2–8 GB.

---

## Build & Run

### Build

```
make mini_nbody_demo
```

Requires: C11 compiler, FFTW3, OpenMP (optional), CUDA toolkit (optional).

### Command-Line Options

```
./mini_nbody_demo -n 100000 -m bh -t 0.7 -dt 0.01 -s 1000 -o output_dir
  -n <N>       Number of particles (default: 10000)
  -m <method>  Force method: direct, bh, pm, p3m (default: bh)
  -t <theta>   Barnes-Hut opening angle (default: 0.7)
  -dt <dt>     Time step (default: 0.01)
  -s <steps>   Number of time steps (default: 100)
  -e <eps>     Softening length (default: 0.05)
  -o <dir>     Output directory for VTK snapshots
  -g <grid>    PM grid size per dimension (default: 256)
  --gpu        Enable GPU acceleration for direct pairs
  --quad       Use quadrupole moments in Barnes-Hut
```

### Example Runs

```bash
# Small cluster, exact forces
./mini_nbody_demo -n 500 -m direct -s 200

# Galaxy simulation, Barnes-Hut
./mini_nbody_demo -n 100000 -m bh -t 0.5 -s 1000 -e 0.02

# Large-scale cosmology box, PM
./mini_nbody_demo -n 10000000 -m pm -g 512 -s 500 -e 0.01

# High-accuracy with P³M
./mini_nbody_demo -n 500000 -m p3m -g 256 -s 500 --quad
```

---

## Initial Conditions

### Plummer Sphere

```c
nbody_plummer_sphere(sys, M_total, R_scale);
```

Density profile: `ρ(r) ∝ (1 + r²/a²)^(-5/2)`. Analytically sampled: cumulative
mass → radius, isotropic velocity from distribution function. Self-consistent
equilibrium for isolated systems.

### Hernquist / NFW Profiles

```c
nbody_hernquist(sys, M_total, a);
nbody_nfw(sys, M200, r_s, c);
```

NFW: `ρ(r) = ρ_s / [(r/r_s)(1+r/r_s)²]`. Truncated at `r_200 = c * r_s`.
Velocity assignment via Eddington inversion or local Maxwellian approximation.

### Galaxy Model (multi-component)

```c
nbody_setup_galaxy(sys, n_bulge, n_disk, n_halo,
                   M_bulge, R_bulge,
                   M_disk, R_disk, H_disk,
                   M_halo, R_halo);
```

Three-component model:
- **Bulge**: spherical Plummer or Hernquist
- **Disk**: exponential surface density Σ(R) = Σ₀ exp(-R/R_d), sech² vertical
  profile, circular velocity + Toomre Q = 1.5 for spiral stability
- **Halo**: NFW, isotropic velocities

---

## Output & Analysis

### VTK Output

```c
nbody_write_vtk(sys, "snapshot_%06d.vtk", step);
```

Per-particle fields: position, velocity, mass, potential, density (adaptive
kernel estimate). Compatible with ParaView, VisIt, yt.

### Energy Diagnostics

| Quantity        | Formula                                |
|-----------------|----------------------------------------|
| Kinetic         | T = ½ Σ m_i v_i²                       |
| Potential       | W = ½ Σ m_i φ_i                        |
| Virial ratio    | Q = 2T / |W|                          |
| Angular mom.    | L = Σ m_i (r_i × v_i)                  |

Monitor `Q` for equilibrium: virial theorem says `Q ≈ 1` for bound systems.
Deviations indicate collapse, evaporation, or numerical error.

### Density Profile

```c
nbody_density_profile(sys, r_bins, nbins, rho);
```

Radial bins (log-spaced), mass per shell → average density `ρ(r)`.
Compare to theoretical profiles (NFW, Hernquist).

### Two-Point Correlation Function

```c
nbody_correlation(sys, r_bins, nbins, xi);
```

```
ξ(r) = ⟨ρ(r)ρ(0)⟩ / ⟨ρ⟩² - 1
```

Clustering statistic. For dark matter: `ξ(r) ∝ r^(-γ)` with `γ ≈ 1.8`.

---

## Performance Characteristics

Typical runtimes on 16-core workstation (3.5 GHz, 64 GB RAM):

| Method   | N          | Time/step   | Memory  | Scaling   |
|----------|------------|-------------|---------|-----------|
| Direct   | 1,000      | 4 ms        | 0.1 MB  | O(N²)     |
| Direct   | 10,000     | 0.4 s       | 1 MB    | —         |
| BH       | 10,000     | 8 ms        | 2 MB    | O(N log N)|
| BH       | 1,000,000  | 1.2 s       | 200 MB  | —         |
| PM       | 10,000,000 | 0.8 s       | 1 GB    | O(N_fft)  |
| P³M      | 10,000,000 | 2.5 s       | 8 GB    | O(N)~     |

---

## References

1. Barnes, J. & Hut, P. (1986). "A hierarchical O(N log N) force-calculation
   algorithm". Nature, 324, 446–449.
2. Hockney, R.W. & Eastwood, J.W. (1988). "Computer Simulation Using Particles".
   CRC Press.
3. Dehnen, W. (2000). "A very fast and momentum-conserving tree code".
   J. Comput. Phys., 179(1), 27–42.
4. Springel, V. (2005). "The cosmological simulation code GADGET-2".
   MNRAS, 364, 1105–1134.
5. Bédorf, J. et al. (2012). "Bonsai: a GPU tree-code". SC '12.

---

## File Structure

```
demos/mini-nbody/
├── README.md              ← this file
├── Makefile
├── main.c                 # driver, CLI, initial conditions
├── nbody_core.c           # direct, BH, PM, P³M backends
├── nbody_octree.c         # octree construction + traversal
├── nbody_pm.c             # PM: CIC, FFT Poisson, interpolation
├── nbody_p3m.c            # P³M: hybrid correction
├── nbody_ic.c             # Plummer, NFW, galaxy models
├── nbody_cuda.cu          # GPU kernels (optional)
└── nbody_io.c             # VTK output, diagnostics
```
