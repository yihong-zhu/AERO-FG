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
const std::string outDir = "output/shockTube/gpu/";
constexpr const char* hardware = "gpu";
#else
using SolverType = Solver;
const std::string outDir = "output/shockTube/cpu/";
constexpr const char* hardware = "cpu";
#endif

void runShockTube(const Mesh& mesh, int nx, double dt, const std::string& prefix){
    Params params;
    params.mu = 0.0;
    params.secondOrder = true;
    params.beta = 1.0/3.0;
    params.entropyFix = true;
    params.dt = dt;
    params.T = 0.01;

    Eigen::Matrix4Xd U0(4, mesh.nNode);
    for(int i=0; i<mesh.nNode; i++){
        double x = mesh.xy(0, i);

        if (x < 0) {
            U0.col(i) = prim2cons(Eigen::Vector4d(1.0, 0.0, 0.0, 1e5)); // left state
        } else {
            U0.col(i) = prim2cons(Eigen::Vector4d(0.125, 0.0, 0.0, 1e4)); // right state
        }
    }

    SolverType solver(mesh, params, U0);
    solver.writeParams(prefix + ".params");
    std::cout << "cfl: " << solver.cfl(params.dt) << std::endl;

    auto start = std::chrono::high_resolution_clock::now();
    solver.run(0, prefix);
    double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
    std::cout << hardware << " wall time (nx = " << nx << "): " << elapsed << " s\n";
}

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";

    auto bcOf = [](double x, double) {
        if (x < -10 + 1e-6) {
            return Wall;
        }else if(x > 10 - 1e-6){
            return Wall;
        }
        return Wall;
    };

    for(int nx : {101, 201, 301, 401}) {
        std::string prefix = outDir + "shockTube_nx" + std::to_string(nx);
        int ny = (nx - 1) / 10 + 1;
        double dt = 3e-5 * 100.0 / (nx - 1);

        Mesh mesh = rectangularMesh(-10, 10, -1, 1, nx, ny, 1.0, true, bcOf);
        mesh.writeMesh(prefix + "_mesh.bin");

        runShockTube(mesh, nx, dt, prefix);

        std::cout << "Finished shock tube simulation with nx = " << nx << std::endl;
    }

    return 0;
}