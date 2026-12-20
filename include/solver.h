#pragma once

#include <Eigen/Dense>
#include <string>
#include "mesh.h"
#include "params.h"
#include <cmath>

class Solver{
    public:
        const Mesh& mesh;
        Params params;
        Eigen::Matrix4Xd U; // conserved variables per node, 4 x nNode
        double t = 0.0; // current time
        double cfl(double dt) const; // compute the CFL number for a given dt
        Eigen::Vector4d V_inlet = Eigen::Vector4d::Constant(NAN); // inlet primitive variables, 4 x 1
        Eigen::Vector4d V_outlet = Eigen::Vector4d::Constant(NAN); // outlet primitive variables, 4 x 1

        Solver(const Mesh& mesh, const Params& params, const Eigen::Matrix4Xd& U0);

        Eigen::Matrix4Xd computeResidual(const Eigen::Matrix4Xd& U) const; // dU_i/dt = -r_i / |C_i|
        void timeStepping(double dt); // one time step
        void run(int saveFreq = -1, const std::string& prefix = ""); // run until T; saveFreq > 0: prefix_NNNN.sol every saveFreq steps (initial, final included), 0: final only, -1: nothing
        void writeSolution(const std::string& filename) const; // write solution to file (binary file)
        void writeParams(const std::string& filename) const; // write parameters to file (plain text file)

        // building blocks of computeResidual
        Eigen::Matrix4Xd primitives(const Eigen::Matrix4Xd& U) const; // convert conserved variables to primitive variables
        void lsqGradients(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& gx, Eigen::Matrix4Xd& gy) const;
        Eigen::Matrix4Xd limiter(const Eigen::Matrix4Xd& V, const Eigen::Matrix4Xd& gx, const Eigen::Matrix4Xd& gy) const;
        void addInteriorFluxes(const Eigen::Matrix4Xd& V, const Eigen::Matrix4Xd& gx, const Eigen::Matrix4Xd& gy, const Eigen::Matrix4Xd& phi, Eigen::Matrix4Xd& r) const;
        void addBoundaryFluxes(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& r) const;
        void applyNoSlip(Eigen::Matrix4Xd& U) const;
};