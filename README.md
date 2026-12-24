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
  |                                                              |--- stage1Kernel
  v                                                              |
[ no-slip              ]   if mu > 0: u = v = 0 at wall nodes ---'
  |
  v
[ computeResidual      ]   Ustar -> r   (same 8 steps as above)
  |
  v
[ stage 2 update       ]   U = 0.5 ((U + Ustar) + dt L)       ---.
  |                                                              |--- stage2Kernel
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
