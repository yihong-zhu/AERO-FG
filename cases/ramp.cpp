#include "mesh.h"
#include "solver.h"
#include "gas.h"

#include <iostream>
#include <cmath>
#include <omp.h>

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
    mesh.writeMesh("output/ramp/ramp_mesh.bin");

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

    Solver solver(mesh, params, U0);
    solver.V_inlet = Eigen::Vector4d(1.225, u0, 0.0, 1e5); // inlet primitive variables
    solver.V_outlet = Eigen::Vector4d(1.225, u0, 0.0, 1e5); // outlet primitive variables
    solver.params.T = 0.06;
    solver.writeParams("output/ramp/ramp.params");
    std::cout << "cfl: " << solver.cfl(params.dt) << std::endl;
    solver.run(250, "output/ramp/ramp");
}