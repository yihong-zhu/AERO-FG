#pragma once

#include <Eigen/Dense>
#include <string>
#include "mesh.h"
#include "params.h"

class Solver{
    public:
        const Mesh& mesh;
        Params params;
        Eigen::Matrix4Xd U; // conserved variables per node, 4 x nNode
        double t = 0.0; // current time
        Eigen::Matrix4Xd Vff; // far-field primitive variables, 4 x nBFace

        Solver(const Mesh& mesh, const Params& params, const Eigen::Matrix4Xd& U0);

        Eigen::Matrix4Xd computeResidual(const Eigen::Matrix4Xd& U) const; // dU_i/dt = -r_i / |C_i|
        void timeStepping(); // one time step
        void run(); // run until final time T
        void writeSolution(const std::string& filename) const; // write solution to file

        // building blocks of computeResidual
        Eigen::Matrix4Xd primitives(const Eigen::Matrix4Xd& U) const; // convert conserved variables to primitive variables
        void lsqGradients(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& gx, Eigen::Matrix4Xd& gy) const;
        Eigen::Matrix4Xd limiter(const Eigen::Matrix4Xd& V, const Eigen::Matrix4Xd& gx, const Eigen::Matrix4Xd& gy) const;
        void addInteriorFluxes(const Eigen::Matrix4Xd& V, const Eigen::Matrix4Xd& gx, const Eigen::Matrix4Xd& gy, const Eigen::Matrix4Xd& phi, Eigen::Matrix4Xd& r) const;
        void addBoundaryFluxes(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& r) const;
        void applyNoSlip(Eigen::Matrix4Xd& U) const;
};