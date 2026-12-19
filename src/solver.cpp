#include "solver.h"
#include "params.h"
#include "gas.h"
#include <Eigen/Dense>

Solver::Solver(const Mesh& mesh, const Params& params, const Eigen::Matrix4Xd& U0) : mesh(mesh), params(params), U(U0) {
    Eigen::Matrix4Xd V0 = primitives(U0);
    Vff.resize(4, mesh.nBFace);
    for(int b=0; b<mesh.nBFace; b++){
        Vff.col(b) = V0.col(mesh.bNode(b));
    }
}

Eigen::Matrix4Xd Solver::primitives(const Eigen::Matrix4Xd& U) const{
    Eigen::Matrix4Xd V(4, mesh.nNode);
    for (int i = 0; i < mesh.nNode; i++) {
        V.col(i) = cons2prim(U.col(i));
    }
    return V;
}

void Solver::lsqGradients(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& gx, Eigen::Matrix4Xd& gy) const{
    // gx = dV/dx, gy = dV/dy, both 4 x nNode
    gx.setZero(4, mesh.nNode);
    gy.setZero(4, mesh.nNode);

    // Loop over edges to compute the right hand side of the least squares system
    for(int e=0; e<mesh.nEdge; e++){ // for each edge
        int i = mesh.edge(0, e);
        int j = mesh.edge(1, e);
        Eigen::Vector2d dx = mesh.xy.col(j) - mesh.xy.col(i);
        Eigen::Vector4d dV = V.col(j) - V.col(i);

        // scale dV by the least squares weights if weightedLsq = true
        if(params.weightedLsq) {
            double dx_norm = dx.norm();
            double w2 = 1.0 / (dx_norm * dx_norm * dx_norm * dx_norm);
            dV *= w2;
        }

        gx.col(i) += dV * dx.x();
        gx.col(j) += dV * dx.x();
        gy.col(i) += dV * dx.y();
        gy.col(j) += dV * dx.y();
    }

    // Apply Minv at each node now to get the gradients
    for(int n=0; n<mesh.nNode; n++){
        // Get the Minv matrix at node n
        Eigen::Matrix2d Minv_n = Eigen::Map<const Eigen::Matrix2d>(mesh.Minv.col(n).data());

        // make copies of gx.col(n) and gy.col(n) before overwriting them
        Eigen::Vector4d gx_n = gx.col(n);
        Eigen::Vector4d gy_n = gy.col(n);

        gx.col(n) = Minv_n(0,0) * gx_n + Minv_n(0,1) * gy_n;
        gy.col(n) = Minv_n(1,0) * gx_n + Minv_n(1,1) * gy_n;
    }
}