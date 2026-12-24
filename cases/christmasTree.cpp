// Low-Mach viscous flow past a Christmas tree: the tree silhouette of chipSimulation/run_tree.cu
// (same coordinates, in m) is a no-slip, adiabatic wall in a body-fitted triangular mesh made by
// cases/christmasTreeMesh.py. Nondimensional free stream rho = 1, c = 1 (p = 1/gamma), so u = Mach.
// Usage: python cases/christmasTreeMesh.py <output_dir> && ./cases/christmasTree <output_dir>
#include "mesh.h"
#include "gas.h"

#include <iostream>
#include <fstream>
#include <cmath>
#include <chrono>
#include <omp.h>

#include "solver.h"
#ifdef USE_GPU
#include "solver_gpu.h"
using SolverType = SolverGPU;
const std::string outDir = "output/christmasTree/gpu/";
constexpr const char* hardware = "gpu";
#else
using SolverType = Solver;
const std::string outDir = "output/christmasTree/cpu/";
constexpr const char* hardware = "cpu";
#endif

// Read the mesh written by christmasTreeMesh.py: counts, xy (2 x nNode), tri (3 x nTri),
// boundary edges (2 x nBEdge, counterclockwise) and their BcType.
Mesh readMesh(const std::string& filename){
    std::ifstream file(filename, std::ios::binary);
    int counts[3];
    file.read(reinterpret_cast<char*>(counts), sizeof(counts));
    Eigen::Matrix2Xd xy(2, counts[0]);
    Eigen::Matrix3Xi tri(3, counts[1]);
    Eigen::Matrix2Xi bEdge(2, counts[2]);
    Eigen::VectorXi bEdgeType(counts[2]);
    file.read(reinterpret_cast<char*>(xy.data()), xy.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(tri.data()), tri.size() * sizeof(int));
    file.read(reinterpret_cast<char*>(bEdge.data()), bEdge.size() * sizeof(int));
    file.read(reinterpret_cast<char*>(bEdgeType.data()), bEdgeType.size() * sizeof(int));
    return Mesh(xy, tri, bEdge, bEdgeType);
}

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";

    std::string meshPrefix = "output/christmasTree/";
    Mesh mesh = readMesh(meshPrefix + "tree_input_mesh.bin");
    mesh.writeMesh(meshPrefix + "tree_mesh.bin");
    std::cout << "nodes: " << mesh.nNode << ", triangles: " << mesh.tri.cols() << "\n";

    // Wind from the left. Re is based on the tree height (trunk bottom 0.035 to star tip 0.475, the
    // cross-stream size), in the laminar vortex-shedding range of bluff bodies.
    double mach = 0.2;
    double Re = 150.0;
    double treeHeight = 0.44;
    double uinf = mach;
    double pinf = 1.0 / gas::gamma;
    double mu = 1.0 * uinf * treeHeight / Re;

    // Shedding period ~ treeHeight / (St U) with St ~ 0.2, about 11 time units (m / c).
    // On the staircase mesh, shedding was established after ~1.5 periods.
    double sheddingPeriod = treeHeight / (0.2 * uinf);
    double tWarmup = 4.0 * sheddingPeriod;
    double tRecord = 2.0 * sheddingPeriod;
    double frameInterval = 0.2;                 // ~55 frames per shedding period

    Params params;
    params.mu = mu;
    params.secondOrder = true;
    params.beta = 1.0/3.0;
    params.useLimiter = false;                  // smooth subsonic flow

    Eigen::Vector4d Vinf(1.0, uinf, 0.0, pinf);
    Eigen::Matrix4Xd U0(4, mesh.nNode);
    for(int i = 0; i < mesh.nNode; i++){
        U0.col(i) = prim2cons(Vinf);            // impulsively started tree
    }

    SolverType solver(mesh, params, U0);
    solver.V_inlet = Vinf;
    solver.p_outlet = pinf;

    // dt from the solver's own CFL number; the staircase run was stable at a reported cfl of 1.94.
    // cfl is linear in dt, so scale a trial dt to the target, then shrink it so frames land on whole steps.
    double cflTarget = 1.6;
    double dtTrial = 1e-3;
    int saveEvery = (int)std::ceil(frameInterval / (dtTrial * cflTarget / solver.cfl(dtTrial)));
    solver.params.dt = frameInterval / saveEvery;
    std::cout << "mu = " << mu << ", dt = " << solver.params.dt << ", cfl: " << solver.cfl(solver.params.dt) << "\n";
    std::cout << "shedding period ~ " << sheddingPeriod << ", warm-up to t = " << tWarmup
              << ", record to t = " << tWarmup + tRecord << " every " << saveEvery << " steps" << std::endl;

    // Warm-up in chunks, printing progress; the cross-stream velocity at a wake probe shows the shedding
    auto start = std::chrono::high_resolution_clock::now();
    int probe = 0;
    for(int i = 0; i < mesh.nNode; i++){
        if((mesh.xy.col(i) - Eigen::Vector2d(0.9, 0.25)).norm() < (mesh.xy.col(probe) - Eigen::Vector2d(0.9, 0.25)).norm()) probe = i;
    }
    double chunk = 0.25 * sheddingPeriod;
    while(solver.t < tWarmup - 1e-9){
        solver.params.T = std::min(solver.t + chunk, tWarmup);
        solver.run(-1);
        Eigen::Matrix4Xd V(4, mesh.nNode);
        solver.primitives(solver.U, V);
        double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
        std::cout << "t = " << solver.t << ", wake probe v/U = " << V(2, probe) / uinf
                  << ", max |u|/U = " << V.row(1).cwiseAbs().maxCoeff() / uinf
                  << ", min p/pinf = " << V.row(3).minCoeff() / pinf << ", " << hardware << " wall time: " << elapsed << " s" << std::endl;
    }

    solver.params.T = tWarmup + tRecord;
    solver.writeParams(outDir + "tree.params");
    solver.run(saveEvery, outDir + "tree");
    double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
    std::cout << "done at t = " << solver.t << ", " << hardware << " wall time: " << elapsed << " s\n";
}
