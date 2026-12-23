#include "mesh.h"
#include "gas.h"

#include <iostream>
#include <cmath>
#include <omp.h>
#include <chrono>

#include "solver.h"
#ifdef USE_GPU
#include "solver_gpu.h"
using SolverType = SolverGPU;
const std::string outDir = "output/ramp/gpu/";
constexpr const char* hardware = "gpu";
#else
using SolverType = Solver;
const std::string outDir = "output/ramp/cpu/";
constexpr const char* hardware = "cpu";
#endif

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";

    auto bcOf = [](double x, double) {
        if (x < 1e-9) {
            return Inlet;
        }else if(x > 4 - 1e-9){
            return Outlet;
        }
        return Wall;
    };

    Mesh mesh = rampMesh(240, 90, 1.0, true, bcOf);
    mesh.writeMesh(outDir + "ramp_mesh.bin");

    Params params;
    params.mu = 0.0; // inviscid flow
    params.secondOrder = true; // second-order scheme
    params.beta = 1.0/3.0;
    params.K = 0.1;
    params.dt = 5e-6;

    Eigen::Matrix4Xd U0(4, mesh.nNode);
    double u0 = 2.0*std::sqrt(gas::gamma*1e5/1.225); // Mach 2.0 exactly
    for(int i=0; i<mesh.nNode; i++){
        // uniform initial condition
        U0.col(i) = prim2cons(Eigen::Vector4d(1.225, u0, 0.0, 1e5));
    }

    SolverType solver(mesh, params, U0);
    solver.V_inlet = Eigen::Vector4d(1.225, u0, 0.0, 1e5); // inlet primitive variables
    solver.p_outlet = 1e5; // outlet pressure
    solver.params.T = 0.06;
    solver.writeParams(outDir + "ramp.params");
    std::cout << "cfl: " << solver.cfl(params.dt) << std::endl;

    auto start = std::chrono::high_resolution_clock::now();
    solver.run(0, outDir + "ramp");
    double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
    std::cout << hardware << " wall time: " << elapsed << " s\n";
}