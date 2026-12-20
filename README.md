# 2D Finite Volume Solver for the Compressible Navier-Stokes Equations
This is a 2D finite volume solver for the compressible Navier-Stokes equations. 

## Requirements
- Python 3.x (for postprocessing scripts)
- C++17 compiler and the eigen library (for the solver)

Example usage: 
```bash
# Create folders for the solver output
mkdir -p output/shockTube/

# Compile the shockTube case
g++ -O3 -fopenmp -Wall -Wextra -Iinclude cases/shockTube.cpp src/mesh.cpp src/solver.cpp -o cases/shockTube

# Runs the shockTube case
# It outputs the solution, mesh, and parameters in the output/shockTube folder
./cases/shockTube

# Postprocesses the shockTube case
cd checks/
python checkShockTube.py
```

## Example Cases
- Shock Tube Problem: `cases/shockTube.cpp`
- Supersonic Flow inside a ramp intake: `cases/ramp.cpp`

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


