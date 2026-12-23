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
const std::string outDir = "output/vortex/gpu/";
constexpr const char* hardware = "gpu";
#else
using SolverType = Solver;
const std::string outDir = "output/vortex/cpu/";
constexpr const char* hardware = "cpu";
#endif

void runVortex(const Mesh& mesh, int nx, double dt, const std::string& prefix){
    Params params;
    params.mu = 0.0;
    params.secondOrder = true;
    params.beta = 1.0/2.0;
    params.entropyFix = true;
    params.dt = dt;
    params.T = 4.0; // run until t = 4.0 to see the vortex ends at x = 1.0
    params.useLimiter = false; // do not apply Venkatakrishnan limiter for this case

    // isentropic vortex parameters
    double x0 = -1.0;
    double y0 = 0.0;
    double beta = 5.0;
    double uinf = 0.5;
    double vinf = 0.0;

    Eigen::Matrix4Xd U0(4, mesh.nNode);
    for(int i=0; i<mesh.nNode; i++){
        double x = mesh.xy(0, i);
        double y = mesh.xy(1, i);

        double r = std::sqrt((x - x0)*(x - x0) + (y - y0)*(y - y0));
        double du = beta/(2*M_PI) * std::exp(0.5 * (1-r*r)) * (y0 - y);
        double dv = beta/(2*M_PI) * std::exp(0.5 * (1-r*r)) * (x - x0);

        double T = 1.0 - (gas::gamma - 1.0) * beta * beta / (8.0 * gas::gamma * M_PI * M_PI) * std::exp(1.0 - r * r);
        double rho = std::pow(T, 1.0 / (gas::gamma - 1.0));
        double p = std::pow(rho, gas::gamma);

        U0.col(i) = prim2cons(Eigen::Vector4d(rho, uinf + du, vinf + dv, p));
    }

    SolverType solver(mesh, params, U0);
    solver.V_inlet = Eigen::Vector4d(1.0, uinf, vinf, 1.0); // far-field primitive variables
    solver.writeParams(prefix + ".params");
    std::cout << "cfl: " << solver.cfl(params.dt) << std::endl;

    auto start = std::chrono::high_resolution_clock::now();
    solver.run(0, prefix);
    double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
    std::cout << hardware << " wall time (nx = " << nx << "): " << elapsed << " s\n";
}

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";

    // domain is [-10, 10] x [-10, 10]
    double x_min = -10.0;
    double x_max = 10.0;
    double y_min = -10.0;
    double y_max = 10.0;

    auto bcOf = [](double, double) { return Inlet; };

    for(int nx : {101, 201, 401}) {
        std::string prefix = outDir + "vortex_nx" + std::to_string(nx);
        int ny = nx;
        double h = (x_max - x_min) / (nx - 1);
        double dt = 0.01 * h / 0.2;

        Mesh mesh = rectangularMesh(x_min, x_max, y_min, y_max, nx, ny, 1.0, false, bcOf);
        mesh.writeMesh(prefix + "_mesh.bin");

        runVortex(mesh, nx, dt, prefix);

        std::cout << "Finished isentropic vortex simulation with nx = " << nx << std::endl;
    }

    return 0;
}