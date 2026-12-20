#include "mesh.h"
#include "solver.h"
#include "gas.h"

#include <iostream>
#include <cmath>
#include <omp.h>

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";

    int nx = 301;
    int ny = 51;

    auto bcOf = [](double x, double) {
        if (std::abs(x) > 10 - 1e-6) {
            return FarField;
        }
        return Wall;
    };

    Mesh mesh = rectangularMesh(-10, 10, -1, 1, nx, ny, 1.0, false, bcOf);
    mesh.writeMesh("output/shockTube/shockTube_mesh.bin");

    Params params;
    params.mu = 0.0; // inviscid flow
    params.secondOrder = true; // first-order scheme
    params.beta = 1.0/3.0;
    params.entropyFix = true;
    params.dt = 1e-5;
    params.T = 0.01;

    Eigen::Matrix4Xd U0(4, mesh.nNode);
    for(int i=0; i<mesh.nNode; i++){
        double x = mesh.xy(0, i);

        if (x < 0) {
            U0.col(i) = prim2cons(Eigen::Vector4d(1.0, 100.0, 0.0, 1e5)); // left state
        } else {
            U0.col(i) = prim2cons(Eigen::Vector4d(0.125, 50, 0.0, 1e4)); // right state
        }
    }

    Solver solver(mesh, params, U0);
    solver.writeParams("output/shockTube/shockTube.params");
    std::cout << "cfl: " << solver.cfl(params.dt) << std::endl;
    solver.run(0, "output/shockTube/shockTube");
    // solver.writeSolution("output/shockTube/shockTube.sol");

    return 0;
}