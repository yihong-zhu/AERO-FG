#include "solver.h"
#include "params.h"
#include "gas.h"
#include <Eigen/Dense>
#include <algorithm>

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

static double venkata(double d1, double d2, double eps2){
    // assume d2 \neq 0, so we reach this function call
    double num = d1*d1 + 2*d1*d2 + eps2;
    double den = d1*d1 + 2*d2*d2 + d1*d2 + eps2;

    return num / den;
}

Eigen::Matrix4Xd Solver::limiter(const Eigen::Matrix4Xd& V, const Eigen::Matrix4Xd& gx, const Eigen::Matrix4Xd& gy) const{
    Eigen::Matrix4Xd phi = Eigen::Matrix4Xd::Ones(4, mesh.nNode); // initialize to 1

    Eigen::Matrix4Xd Vmax = V;
    Eigen::Matrix4Xd Vmin = V;

    // loop over each edge to find the max and min of V for that cell
    for(int e=0; e<mesh.nEdge; e++){
        int i = mesh.edge(0, e);
        int j = mesh.edge(1, e);

        Vmax.col(i) = Vmax.col(i).cwiseMax(V.col(j));
        Vmin.col(i) = Vmin.col(i).cwiseMin(V.col(j));

        Vmax.col(j) = Vmax.col(j).cwiseMax(V.col(i));
        Vmin.col(j) = Vmin.col(j).cwiseMin(V.col(i));
    }

    // loop over each edge to compute the limiter
    for(int e=0; e<mesh.nEdge; e++){
        int i = mesh.edge(0, e);
        int j = mesh.edge(1, e);

        double eps2i = params.K * mesh.h(i) * params.K * mesh.h(i) * params.K * mesh.h(i); // (Kh_i)^3
        double eps2j = params.K * mesh.h(j) * params.K * mesh.h(j) * params.K * mesh.h(j); // (Kh_j)^3

        Eigen::Vector4d dV = V.col(j) - V.col(i);
        Eigen::Vector2d dx = mesh.xy.col(j) - mesh.xy.col(i);

        Eigen::Vector4d d2i = (0.5 - params.beta)*dV + params.beta * (gx.col(i)*dx.x() + gy.col(i)*dx.y());
        Eigen::Vector4d d2j = -(0.5 - params.beta)*dV - params.beta * (gx.col(j)*dx.x() + gy.col(j)*dx.y());

        // Compute the limiter using the venkata function
        for(int k=0; k<4; k++){
            // i end: node i's increment toward M_ij, node i's bounds, limits phi_i
            if (d2i(k) != 0) {
                double d1;
                if (d2i(k) > 0) {
                    d1 = Vmax(k, i) - V(k, i);
                } else {
                    d1 = Vmin(k, i) - V(k, i);
                }
                phi(k, i) = std::min(phi(k, i), venkata(d1, d2i(k), eps2i));
            }

            // j end: node j's increment toward M_ij, node j's bounds, limits phi_j
            if (d2j(k) != 0) {
                double d1;
                if (d2j(k) > 0) {
                    d1 = Vmax(k, j) - V(k, j);
                } else {
                    d1 = Vmin(k, j) - V(k, j);
                }
                phi(k, j) = std::min(phi(k, j), venkata(d1, d2j(k), eps2j));
            }
        }
    }
    return phi;
}