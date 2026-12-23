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
const std::string outDir = "output/flatPlate/gpu/";
constexpr const char* hardware = "gpu";
#else
using SolverType = Solver;
const std::string outDir = "output/flatPlate/cpu/";
constexpr const char* hardware = "cpu";
#endif

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";

    // laminar flat plate on [0, 1], nondimensional free stream rho = 1, c = 1 (p = 1/gamma), so u = Mach.
    // M = 0.3 keeps compressibility effects on the Blasius profile small (~1% wall temperature rise)
    double mach = 0.3;
    double Re = 1e5; // based on the plate length L = 1
    double rhoinf = 1.0;
    double uinf = mach;
    double pinf = 1.0 / gas::gamma;
    double mu = rhoinf * uinf * 1.0 / Re;

    // first cell height for y+ = 1 at x = 0.25 (the first Blasius station), from Cf = 0.664 / sqrt(Re_x);
    // y+ <= 1 downstream since Cf decreases
    double Cf = 0.664 / std::sqrt(Re * 0.25);
    double dy1 = mu / (rhoinf * uinf * std::sqrt(0.5 * Cf));

    // domain [-0.25, 1] x [0, 0.5] (~30 boundary-layer thicknesses high); dx = 0.01 puts a node at the leading edge x = 0.
    // ny is the smallest count whose first spacing with ratio yStretch is <= dy1
    double x_min = -0.25;
    double x_max = 1.0;
    double y_max = 0.5;
    int nx = 126;
    double yStretch = 1.08;
    int ny = int(std::ceil(1 + std::log(1 + y_max * (yStretch - 1) / dy1) / std::log(yStretch)));

    auto bcOf = [x_min](double x, double y) {
        if (x < x_min + 1e-9) {
            return Inlet;
        }
        if (y < 1e-12 && x > 0) {
            return Wall; // the plate
        }
        return Outlet; // top, outlet, and y = 0 upstream of the plate: free stream
    };

    Mesh mesh = rectangularMesh(x_min, x_max, 0.0, y_max, nx, ny, yStretch, false, bcOf);
    mesh.writeMesh(outDir + "flatPlate_mesh.bin");
    std::cout << "ny = " << ny << ", first cell height = " << mesh.xy(1, nx) << " (target " << dy1 << ")" << std::endl;

    Params params;
    params.mu = mu;
    params.secondOrder = true;
    params.beta = 1.0/3.0;
    params.useLimiter = false; // smooth subsonic flow
    params.dt = 0.28 * dy1;
    params.T = 15.0; // ~4.5 plate flow-through times L / U, to reach steady state

    Eigen::Vector4d Vinf(rhoinf, uinf, 0.0, pinf);
    Eigen::Matrix4Xd U0(4, mesh.nNode);
    for(int i=0; i<mesh.nNode; i++){
        // uniform initial condition (impulsively started plate)
        U0.col(i) = prim2cons(Vinf);
    }

    SolverType solver(mesh, params, U0);
    solver.V_inlet = Vinf;
    solver.p_outlet = pinf;
    solver.writeParams(outDir + "flatPlate.params");
    std::cout << "cfl: " << solver.cfl(params.dt) << std::endl;

    auto start = std::chrono::high_resolution_clock::now();
    solver.run(int(params.T / params.dt) / 10, outDir + "flatPlate"); // ~10 snapshots to judge steadiness
    double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
    std::cout << hardware << " wall time: " << elapsed << " s\n";
}
