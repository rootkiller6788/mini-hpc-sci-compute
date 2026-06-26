# Theory Notes — Physics Simulation Methods

## N-Body Simulation

Gravity for N particles via Newton's law: `F_ij = G * m_i * m_j / r_ij²`.

### Methods
- **Direct Sum O(N²)**: Compute all pairwise forces. Simple but slow.
- **Barnes-Hut O(N log N)**: Build octree, approximate distant groups by center of mass. Opening angle θ controls accuracy: cell_size / distance < θ.
- **Particle-Mesh (PM)**: Assign density to grid (CIC interpolation), solve Poisson with FFT, interpolate forces back. Fast but low resolution.
- **P³M**: PM + direct summation for close pairs.

## CFD: Lattice Boltzmann Method

### D2Q9 Scheme
9 discrete velocities on a 2D lattice. `e_k ∈ {(0,0), (±1,0), (0,±1), (±1,±1)}`.

### BGK Collision
`f_k'(x,t) = f_k(x,t) - (f_k - f_k^eq)/τ` where `f_k^eq = w_k * ρ * [1 + e_k·u/c_s² + (e_k·u)²/(2c_s⁴) - u²/(2c_s²)]`.

### Smagorinsky LES
Eddy viscosity model for turbulence: `ν_t = (C_s Δ)² |S|`, with strain rate from non-equilibrium distribution.

### Boundary Conditions
- Bounce-back: no-slip walls
- Periodic: wrap-around
- Zou-He: prescribed velocity/pressure inlet/outlet

## Molecular Dynamics

### Lennard-Jones Potential
`V(r) = 4ε[(σ/r)¹² - (σ/r)⁶]`. Attractive r⁻⁶ (van der Waals), repulsive r⁻¹² (Pauli exclusion).

### Integration
**Velocity Verlet**: `v(t+½Δt) = v(t) + ½a(t)Δt`, `x(t+Δt) = x(t) + v(t+½Δt)Δt`, compute `a(t+Δt)`, `v(t+Δt) = v(t+½Δt) + ½a(t+Δt)Δt`.

### Ensembles
- **NVE**: Microcanonical, constant energy
- **NVT**: Canonical, thermostats needed

### Thermostats
- **Andersen**: Random velocity reassignment at rate ν
- **Berendsen**: Velocity rescaling with relaxation time τ
- **Nosé-Hoover**: Extended Lagrangian with heat bath coordinate ξ

### Neighbor Lists
Verlet list with skin: particles within r_cut + skin are stored. Rebuild when max displacement exceeds skin/2.

## Smoothed Particle Hydrodynamics

### Kernel Approximation
`A(r) ≈ Σ_j m_j A_j / ρ_j * W(|r - r_j|, h)`.

### Cubic Spline Kernel
`W(q) = 1/(πh³) * { 1 - 1.5q² + 0.75q³, q≤1; 0.25(2-q)³, 1<q≤2; 0, q>2 }` where q = r/h.

### Density
`ρ_i = Σ_j m_j * W_ij`. Pressure from equation of state: `p = k * (ρ/ρ₀)^γ`.

### Momentum Equation
`dv_i/dt = -Σ_j m_j * (p_i/ρ_i² + p_j/ρ_j² + Π_ij) * ∇_i W_ij` where Π_ij is artificial viscosity.

### XSPH
Velocity smoothing: `v_i^xpsh = v_i + ε * Σ_j m_j/ρ_ij * (v_j - v_i) * W_ij`.

## Climate & Weather Modeling

### Shallow Water Equations
`∂h/∂t + ∇·(hu) = 0`, `∂u/∂t + u·∇u + f k×u = -g∇h`. f = f₀ + βy (beta-plane).

### Arakawa C-Grid
Staggered: h at cell centers, u at east/west faces, v at north/south faces. Prevents grid-scale noise.

### Semi-Lagrangian Advection
Trace characteristics backward: `φ(x, t+Δt) = φ(x - u·Δt, t)`. Interpolate with bilinear/cubic.

### Rossby Waves
Planetary waves from β effect: `ω = -βk/(k² + l²)`. Phase speed westward.

### Radiation Model
`C ∂T/∂t = (1-α)S - εσT⁴`, with S = S₀ * cos(solar zenith) / π. Simple greenhouse: outgoing reduced by atmospheric transmission τ.
