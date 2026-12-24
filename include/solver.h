#pragma once

#include <Eigen/Dense>
#include <string>
#include "mesh.h"
#include "params.h"
#include <cmath>

class Solver{
    public:
        Eigen::Matrix4Xd V, gx, gy, phi, r;  // work arrays, 4 x nNode
        Eigen::Matrix4Xd F;                  // 4 x nEdge
        Eigen::Matrix4Xd Fb;                 // 4 x nBFace
        Eigen::Matrix4Xd Ustar;              // RK2 work arrays, 4 x nNode

        const Mesh& mesh;
        Params params;
        double t = 0.0; // current time
        double p_outlet = NAN; // back pressure at outlet
        Eigen::Matrix4Xd U; // conserved variables per node, 4 x nNode
        Eigen::Vector4d V_inlet = Eigen::Vector4d::Constant(NAN); // inlet primitive variables, 4 x 1

        Solver(const Mesh& mesh, const Params& params, const Eigen::Matrix4Xd& U0);

        void computeResidual(const Eigen::Matrix4Xd& U, Eigen::Matrix4Xd& r); // dU_i/dt = -r_i / |C_i|
        void timeStepping(double dt); // one time step
        void run(int saveFreq = -1, const std::string& prefix = ""); // run until T; saveFreq > 0: prefix_NNNN.sol every saveFreq steps (initial, final included), 0: final only, -1: nothing
        void writeSolution(const std::string& filename) const; // write solution to file (binary file)
        void writeParams(const std::string& filename) const; // write parameters to file (plain text file)

        // building blocks of computeResidual
        void primitives(const Eigen::Matrix4Xd& U, Eigen::Matrix4Xd& V) const; // convert conserved variables to primitive variables
        void lsqGradients(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& gx, Eigen::Matrix4Xd& gy) const;
        void gradientLimiter(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& gx, Eigen::Matrix4Xd& gy, Eigen::Matrix4Xd& phi);
        void interiorFluxes(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& gx, Eigen::Matrix4Xd& gy, const Eigen::Matrix4Xd& phi);
        void boundaryFluxes(const Eigen::Matrix4Xd& V);
        void fluxGather(const Eigen::Matrix4Xd& F, const Eigen::Matrix4Xd& Fb, Eigen::Matrix4Xd& r) const;
        void stage1(const Eigen::Matrix4Xd& U, Eigen::Matrix4Xd& Ustar, const Eigen::Matrix4Xd& r, double dt) const;
        void stage2(const Eigen::Matrix4Xd& Ustar, Eigen::Matrix4Xd& U, const Eigen::Matrix4Xd& r, double dt) const;

        // compute max cfl
        double cfl(double dt) const;
};
