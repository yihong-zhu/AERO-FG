# 2D Finite Volume Solver for the Compressible Navier-Stokes Equations
This is a 2D finite volume solver for the compressible Navier-Stokes equations, implemented in both OpenMP and CUDA. 

## Requirements
- Python 3.x (for postprocessing scripts)
- C++17 compiler and the eigen library (for the solver)
- NVCC compiler and CUDA

Usage: 
```bash
# Create folders for the solver output
mkdir -p output/shockTube/cpu/
mkdir -p output/shockTube/gpu/

# Compile all cases
make -j 4

# Runs the shockTube case
# It outputs the solution, mesh, and parameters in the output/shockTube folder
./cases/shockTube
./cases/shockTube_gpu

# Postprocesses the shockTube case
cd checks/
python checkShockTube.py
python checkShockTube.py gpu
```

## Example Cases
- Shock Tube Problem: `cases/shockTube.cpp`
- Supersonic Flow inside a ramp intake: `cases/ramp.cpp`
- Isentropic vortex advection: `cases/isentropicVortex.cpp`
- Low Mach viscous flow over a flat plate: `cases/flatPlate.cpp`

## Solver Capabilities
The solver settings are found in `include/params.h`. 

The solver supports the following features:
- Perfect gas equation of state
- Invisicid and viscous flow
- Unstructured triangular meshes
- Constant and linear spatial reconstruction
  - Linear reconstruction uses the Venkatakrishnan slope limiter
- Heun RK2 time stepping schemes with fixed time step
- Harten-Hyman entropy fix for the Roe flux (applied only to acoustic waves)

## Implementation Details
Below shows how the functions/kernels are fused for one time step, as implemented in `timeStepping` for both `src/solver.cpp` and `src/solver_gpu.cu`. 

One call of `timeStepping(dt)` (Heun RK2), from top to bottom. Each box is one of the original, separate kernels;
the brackets on the right show which of them are now fused into one function/kernel:
```
  U
  |
  |   computeResidual(U, r) ............................................................
  v
[ primitives           ]   U -> V
  |
  v
[ lsq gradient         ]   V -> gx, gy                        ---.
  |                                                              |
  v                                                              |
[ limiter min/max      ]   V -> Vmax, Vmin                       |--- gradientLimiter
  |                                                              |    (two neighbour loops; Vmax,
  v                                                              |     Vmin never stored)
[ limiter phi          ]   V, gx, gy, Vmax, Vmin -> phi       ---'
  |
  v
[ edge flux            ]   V, gx, gy, phi -> F  (per edge)
  |
  v
[ boundary flux        ]   V -> Fb  (per boundary face)
  |
  v
[ interior gather      ]   F -> r                             ---.
  |                                                              |--- fluxGather
  v                                                              |    (r_n written once)
[ boundary gather      ]   Fb -> r                            ---'
  |
  |   end of computeResidual(U, r) .....................................................
  v
[ stage 1 update       ]   Ustar = U + dt L,  L = -r / area   ---.
  |                                                              |--- stage1
  v                                                              |
[ no-slip              ]   if mu > 0: u = v = 0 at wall nodes ---'
  |
  v
[ computeResidual      ]   Ustar -> r   (same 8 steps as above)
  |
  v
[ stage 2 update       ]   U = 0.5 ((U + Ustar) + dt L)       ---.
  |                                                              |--- stage2
  v                                                              |
[ no-slip              ]   if mu > 0: u = v = 0 at wall nodes ---'
  |
  v
  U   (next time step)
```
- With the limiter off, `lsqGradients` (GPU: `gradientKernel`) computes gx, gy alone and phi stays 1.
- After fusion, each residual is 5 kernels (primitives, gradientLimiter, edge flux, boundary flux, fluxGather), so one
  time step is 2 x 5 + 2 = 12 kernel launches.

Not fused, and why:
- edge flux + gather: an edge contributes to two nodes, so fusing needs atomic adds, which change the summation order
- primitives + gradient: the gradient at node n needs V at the neighbours, which other threads compute in the same launch.

## Profiling the GPU runs
The flag `-t cuda` makes the profiler trace all CUDA API calls (and only CUDA). The default also traces other things like file I/O. 

The flag `-s none` turns off CPU sampling. 

The flag `--cpuctxsw=none` turns off tracing of OS thread context switches (i.e. which thread runs on which core and when)

The flag `--stats=true` converts the report to SQLite and prints the summary directly in terminal. Without it, nsys only writes `.nsys-rep`, which we would use the GUI to open. 

The flag `-o` outputs the reports with the given prefix.
```bash
nsys profile -t cuda -s none --cpuctxsw=none --stats=true -o /tmp/ramp_profile ./cases/ramp_gpu
```

## Effective GPU memory bandwidth
The effective bandwidth is the minimum number of bytes one time step has to move, divided by the measured time per step.
Assuming every array is read once and written once, and that repeated neighbour reads are served from cache, each kernel
moves (double = 8 bytes, int = 4 bytes, char = 1 byte; $N$ nodes, $E$ edges, boundary faces neglected). This code works with FP64. 

| Kernel            | Reads                                                                                   | Writes                         | Bytes                 |
|:------------------|:----------------------------------------------------------------------------------------|:-------------------------------|:---------------------:|
| `primitives`      | $U$ (32N)                                                                               | $V$ (32N)                      | $64N$                 |
| `gradientLimiter` | $V$ (32N), xy (16N), Minv (32N), h (8N), nodeEdgeStart (4N), nodeEdge (8E), edge (8E)   | $g_x, g_y, \phi$ (96N)         | $188N + 16E$          |
| `edgeFlux`        | edge (8E), nu (16E), xy (16N), $V, g_x, g_y, \phi$ (128N)                               | $F$ (32E)                      | $144N + 56E$          |
| `fluxGather`      | nodeEdgeStart (4N), nodeEdge (8E), edge (4E, first node only), $F$ (32E)                | $r$ (32N)                      | $36N + 44E$           |
| **One residual**  |                                                                                         |                                | $\mathbf{432N + 116E}$ |
| `stage1`          | $U$ (32N), $r$ (32N), area (8N), isWall (1N)                                            | $U^*$ (32N)                    | $105N$                |
| `stage2`          | $U$ (32N), $U^*$ (32N), $r$ (32N), area (8N), isWall (1N)                               | $U$ (32N)                      | $137N$                |
| **One time step** (2 residuals + 2 stages) |                                                                |                                | $\mathbf{1106N + 232E}$ |

For a triangle mesh $E \approx 3N$, so one time step moves about 1.8 kB per node, and

$$\text{effective bandwidth} = \frac{(1106N + 232E )\ \text{bytes}}{\text{time per step}}$$

This is for the limiter-on path; with the limiter off, `gradientKernel` does not write $\phi$.

## CPU vs GPU performance
Ramp case, refined by factors 1, 2, 4, 8 with $\Delta t = 5\times10^{-6} \cdot 240 / n_x$ (cfl $\approx 1.02$ on every mesh), 2000 time steps each.

| Mesh size            | Nodes $N$ | Edges $E$ | Steps | CPU wall clock (s) | CPU per step (ms) | GPU wall clock (s) | GPU per step (ms) | Speedup | GPU BW, GB/s (% of peak) |
|:--------------------:|:---------:|:---------:|:-----:|:------------------:|:-----------------:|:------------------:|:-----------------:|:-------:|:------------------------:|
| $240 \times 90$      | 21,931    | 65,130    | 2,000 | 8.24               | 4.12              | 0.792              | 0.396             | $10.4\times$ | 99 (43%)                 |
| $480 \times 180$     | 87,061    | 259,860   | 2,000 | 35.0               | 17.5              | 2.82               | 1.41              | $12.4\times$ | 111 (48%)                |
| $960 \times 360$     | 346,921   | 1,038,120 | 2,000 | 151.9              | 76.0              | 10.4               | 5.21              | $14.6\times$ | 120 (51%)                |
| $1920 \times 720$    | 1,385,041 | 4,149,840 | 2,000 | 600.7              | 300               | 40.7               | 20.3              | $14.8\times$ | 123 (53%)                |

CPU: 4 cores of an AMD EPYC 7543P with OpenMP. GPU: 1/4 MIG slice of an NVIDIA A30 (peak 233 GB/s). The GPU bandwidth is the effective bandwidth defined above, $(1106N + 232E)$ bytes per step divided by the GPU time per step. The wall clock covers `run`, i.e. the time stepping plus writing the final solution file.

![Performance Comparison](checks/performance_comparison.png)
