#include "mesh.h"
#include "solver.h"
#include "gas.h"

#include <iostream>
#include <cmath>
#include <omp.h>

void runShockTube(const Mesh& mesh, int nx, double dt){
    std::string prefix = "output/shockTube/shockTube_nx" + std::to_string(nx);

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
            U0.col(i) = prim2cons(Eigen::Vector4d(1.0, 100.0, 0.0, 1e5)); // left state
        } else {
            U0.col(i) = prim2cons(Eigen::Vector4d(0.125, 50, 0.0, 1e4)); // right state
        }
    }

    Solver solver(mesh, params, U0);
    solver.V_inlet = Eigen::Vector4d(1.0, 100.0, 0.0, 1e5); // left state
    solver.V_outlet = Eigen::Vector4d(0.125, 50, 0.0, 1e4); // right state
    solver.writeParams(prefix + ".params");
    std::cout << "cfl: " << solver.cfl(params.dt) << std::endl;
    solver.run(0, prefix);
}

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";

    auto bcOf = [](double x, double) {
        if (x < -10 + 1e-6) {
            return Inlet;
        }else if(x > 10 - 1e-6){
            return Outlet;
        }
        return Wall;
    };

    for(int nx : {101, 201, 401, 801}) {
        int ny = (nx - 1) / 10 + 1;
        double dt = 3e-5 * 100.0 / (nx - 1);

        Mesh mesh = rectangularMesh(-10, 10, -1, 1, nx, ny, 1.0, false, bcOf);
        mesh.writeMesh("output/shockTube/shockTube_nx" + std::to_string(nx) + "_mesh.bin");

        runShockTube(mesh, nx, dt);

        std::cout << "Finished shock tube simulation with nx = " << nx << std::endl;
    }

    return 0;
}