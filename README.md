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

## Solver Details
The solver settings are found in `include/params.h`. 

The solver supports the following features:
- Perfect gas equation of state
- Invisicid and viscous flow
- Unstructured triangular meshes
- Constant and linear spatial reconstruction
  - Linear reconstruction uses the Venkatakrishnan slope limiter
- Heun RK2 time stepping schemes with fixed time step
- Harten-Hyman entropy fix for the Roe flux (applied only to acoustic waves)

## Profiling the GPU runs
The flag `-t cuda` makes the profiler trace all CUDA API calls (and only CUDA). The default also traces other things like file I/O. 

The flag `-s none` turns off CPU sampling. 

The flag `--cpuctxsw=none` turns off tracing of OS thread context switches (i.e. which thread runs on which core and when)

The flag `--stats=true` converts the report to SQLite and prints the summary directly in terminal. Without it, nsys only writes `.nsys-rep`, which we would use the GUI to open. 

The flag `-o` outputs the reports with the given prefix.
```bash
nsys profile -t cuda -s none --cpuctxsw=none --stats=true -o /tmp/ramp_profile ./cases/ramp_gpu
```
