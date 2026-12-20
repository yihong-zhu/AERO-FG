#include "solver.h"
#include "params.h"
#include "gas.h"
#include "roe.h"
#include "viscous.h"
#include "farfield.h"

#include <Eigen/Dense>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

Solver::Solver(const Mesh& mesh, const Params& params, const Eigen::Matrix4Xd& U0) : mesh(mesh), params(params), U(U0) {
    // empty constructor, which is intended. It just takes in the mesh, params, and initial condition U0, and initializes the Solver object.
}

Eigen::Matrix4Xd Solver::primitives(const Eigen::Matrix4Xd& U) const{
    Eigen::Matrix4Xd V(4, mesh.nNode);

    #pragma omp parallel for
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
    #pragma omp parallel for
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

void Solver::addInteriorFluxes(const Eigen::Matrix4Xd& V, const Eigen::Matrix4Xd& gx, const Eigen::Matrix4Xd& gy, const Eigen::Matrix4Xd& phi, Eigen::Matrix4Xd& r) const {
    Eigen::Matrix4Xd F(4, mesh.nEdge); // flux at each edge

    #pragma omp parallel for
    for(int e=0; e<mesh.nEdge; e++){
        int i = mesh.edge(0, e);
        int j = mesh.edge(1, e);

        Eigen::Vector2d dx = mesh.xy.col(j) - mesh.xy.col(i);
        Eigen::Vector2d nu = mesh.nu.col(e);
        double len = nu.norm();
        Eigen::Vector2d n = nu / len; // normalized normal vector

        Eigen::Vector4d dV = V.col(j) - V.col(i);

        Eigen::Vector4d VL, VR; 
        if(params.secondOrder){ 
            // linear reconstruction with venkata limiter, second order scheme  
            VL = V.col(i) + (0.5 - params.beta) * dV + params.beta * phi.col(i).cwiseProduct(gx.col(i)*dx.x() + gy.col(i)*dx.y());
            VR = V.col(j) - (0.5 - params.beta) * dV - params.beta * phi.col(j).cwiseProduct(gx.col(j)*dx.x() + gy.col(j)*dx.y());
        }else{ 
            // constant reconstruction, first-order scheme
            VL = V.col(i);
            VR = V.col(j);
        }

        // convective flux
        Eigen::Vector4d Fc = roeFlux(VL, VR, n, params.entropyFix) * len;

        // viscous flux
        Eigen::Vector4d Fv = Eigen::Vector4d::Zero();
        if(params.mu > 0){
            // nodal gradients, rows of gx/gy: 0 rho, 1 u, 2 v, 3 p
            Eigen::Vector2d gradRhoI(gx(0,i), gy(0,i)), gradRhoJ(gx(0,j), gy(0,j));
            Eigen::Vector2d gradUI(gx(1,i), gy(1,i)),   gradUJ(gx(1,j), gy(1,j));
            Eigen::Vector2d gradVI(gx(2,i), gy(2,i)),   gradVJ(gx(2,j), gy(2,j));
            Eigen::Vector2d gradPI(gx(3,i), gy(3,i)),   gradPJ(gx(3,j), gy(3,j));

            // compute temperature gradients at nodes i and j
            double TI = temperature(V.col(i));
            double TJ = temperature(V.col(j));
            Eigen::Vector2d gradTI = temperatureGradient(V.col(i), gradRhoI, gradPI);
            Eigen::Vector2d gradTJ = temperatureGradient(V.col(j), gradRhoJ, gradPJ);

            // edge-corrected gradients at the edge midpoint
            Eigen::Vector2d gradu = faceGradient(gradUI, gradUJ, V(1,i), V(1,j), dx);
            Eigen::Vector2d gradv = faceGradient(gradVI, gradVJ, V(2,i), V(2,j), dx);
            Eigen::Vector2d gradT = faceGradient(gradTI, gradTJ, TI, TJ, dx);

            double uAvg = 0.5 * (V(1,i) + V(1,j));
            double vAvg = 0.5 * (V(2,i) + V(2,j));
            Fv = viscousFlux(uAvg, vAvg, gradu, gradv, gradT, nu, params.mu); // use nu, need full length
        }

        F.col(e) = Fc - Fv; // total flux at edge e
    }

    for(int e=0; e<mesh.nEdge; e++){
        int i = mesh.edge(0, e);
        int j = mesh.edge(1, e);

        r.col(i) += F.col(e);
        r.col(j) -= F.col(e);
    }
}

void Solver::addBoundaryFluxes(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& r) const {
    for(int b=0; b<mesh.nBFace; b++){
        int i = mesh.bNode(b);
        Eigen::Vector2d nub = mesh.bNu.col(b);
        double len = nub.norm();

        if(mesh.bType(b) == Wall){ // wall boundary
            r.col(i) += Eigen::Vector4d(0, V(3, i) * nub.x(), V(3, i) * nub.y(), 0); // wall flux carries pressure only
        }else if(mesh.bType(b) == Inlet){
            r.col(i) += farFieldFlux(V.col(i), V_inlet, nub/len) * len;
        }else if(mesh.bType(b) == Outlet){
            r.col(i) += farFieldFlux(V.col(i), V_outlet, nub/len) * len;
        }
    }
}

void Solver::applyNoSlip(Eigen::Matrix4Xd& U) const {
    #pragma omp parallel for
    for(int i=0; i<mesh.nNode; i++){
        if(mesh.isWall(i)){
            U(1, i) = 0.0; // rho u = 0
            U(2, i) = 0.0; // rho v = 0
        }
    }
}

Eigen::Matrix4Xd Solver::computeResidual(const Eigen::Matrix4Xd& U) const {
    // convert conserved variables to primitive variables
    Eigen::Matrix4Xd V = primitives(U);

    // Compute least square gradients, always needed for viscous fluxes, and also needed for second order scheme
    Eigen::Matrix4Xd gx, gy;
    lsqGradients(V, gx, gy);

    // Compute limiter if needed
    Eigen::Matrix4Xd phi = Eigen::Matrix4Xd::Ones(4, mesh.nNode);
    if(params.secondOrder && params.useLimiter){
        phi = limiter(V, gx, gy);
    }

    Eigen::Matrix4Xd r = Eigen::Matrix4Xd::Zero(4, mesh.nNode);
    addInteriorFluxes(V, gx, gy, phi, r);
    addBoundaryFluxes(V, r);
    return r;
}

void Solver::timeStepping(double dt){
    // Perform a single time step
    Eigen::Matrix4Xd Un = U; // store the current solution
    Eigen::Matrix4Xd L = -(computeResidual(Un).array().rowwise() / mesh.area.transpose().array()).matrix();
    Eigen::Matrix4Xd Ustar = Un + dt * L; // first stage of RK2
    if(params.mu > 0){
        applyNoSlip(Ustar); // enforce no-slip boundary condition for viscous flow
    }
    L = -(computeResidual(Ustar).array().rowwise() / mesh.area.transpose().array()).matrix();
    U = 0.5 * (Un + Ustar + dt * L); // update

    if(params.mu > 0){
        applyNoSlip(U); // enforce no-slip boundary condition for viscous flow
    }

    t += dt; // update time
}

void Solver::run(int saveFreq, const std::string& prefix){
    // saveFreq > 0: snapshot every saveFreq steps, initial and final state included
    // saveFreq = 0: final solution only, written to prefix.sol
    // saveFreq = -1: nothing saved
    // files are prefix_0000.sol, prefix_0001.sol, ... numbered by snapshot (each file stores its own t)
    int snapshot = 0;
    auto save = [&]() {
        std::ostringstream name;
        name << prefix << "_" << std::setw(4) << std::setfill('0') << snapshot << ".sol";
        writeSolution(name.str());
        snapshot++;
    };

    if (saveFreq > 0) {
        save();
    }

    int step = 0;
    while(t < params.T - 1e-12){
        double dt = std::min(params.dt, params.T - t); // adjust dt for the last step to land on T
        timeStepping(dt);
        step++;

        if (saveFreq > 0 && step % saveFreq == 0) {
            save();
        }
    }

    if (saveFreq == 0) {
        // we have saveFreq == 0, so we only save the final solution to prefix.sol
        writeSolution(prefix + ".sol");
    }else if(saveFreq > 0 && step % saveFreq != 0){
        // save the final solution, unless the last step was already saved
        save();
    }
}

void Solver::writeSolution(const std::string& filename) const {
    Eigen::Matrix4Xd V = primitives(U); // store primitive variables for output

    std::ofstream file(filename, std::ios::binary);
    if (!file){
        std::cerr << "cannot open " << filename << "\n"; 
        return; 
    }
    int nNode = mesh.nNode;
    file.write(reinterpret_cast<const char*>(&nNode), sizeof(int));
    file.write(reinterpret_cast<const char*>(&t), sizeof(double));
    file.write(reinterpret_cast<const char*>(V.data()), V.size() * sizeof(double));
}

void Solver::writeParams(const std::string& filename) const {
    std::ofstream file(filename);
    file << std::setprecision(17);
    file << "gamma = " << gas::gamma << "\n"
         << "R = " << gas::R << "\n"
         << "Pr = " << gas::Pr << "\n"
         << "mu = " << params.mu << "\n"
         << "secondOrder = " << params.secondOrder << "\n"
         << "beta = " << params.beta << "\n"
         << "limiter = " << params.useLimiter << "\n"
         << "K = " << params.K << "\n"
         << "weightedLsq = " << params.weightedLsq << "\n"
         << "entropyFix = " << params.entropyFix << "\n"
         << "dt = " << params.dt << "\n"
         << "T = " << params.T << "\n"
         << "nNode = " << mesh.nNode << "\n"
         << "\n"
         << "V_inlet = " << V_inlet.transpose() << "\n"
         << "V_outlet = " << V_outlet.transpose() << "\n";
}

double Solver::cfl(double dt) const {
    // CFL = max_i dt/(2|C_i|) sum_j lambda_ij |nu_ij|, lambda = |v.n| + c, over edges and boundary half-edges.
    // The 1/2 makes it reduce to (|u|+c) dt/dx on a 1D uniform mesh; first-order upwind + forward Euler
    // (and so Heun) stays positive for CFL <= 1.
    Eigen::Matrix4Xd V = primitives(U);
    auto lambda = [&](int k, const Eigen::Vector2d& n) {
        double c = std::sqrt(gas::gamma * V(3, k) / V(0, k));
        return std::abs(V(1, k) * n.x() + V(2, k) * n.y()) + c;
    };

    Eigen::VectorXd sum = Eigen::VectorXd::Zero(mesh.nNode); // sum_j lambda_ij |nu_ij| per node

    // interior edges, lambda_ij = max of the two nodal values; serial, since both ends are updated
    for (int e = 0; e < mesh.nEdge; e++) {
        int i = mesh.edge(0, e);
        int j = mesh.edge(1, e);
        double len = mesh.nu.col(e).norm();
        Eigen::Vector2d n = mesh.nu.col(e) / len;
        double lam = std::max(lambda(i, n), lambda(j, n));
        sum(i) += lam * len;
        sum(j) += lam * len;
    }

    // boundary half-edges, node's own value
    for (int b = 0; b < mesh.nBFace; b++) {
        int i = mesh.bNode(b);
        double len = mesh.bNu.col(b).norm();
        Eigen::Vector2d n = mesh.bNu.col(b) / len;
        sum(i) += lambda(i, n) * len;
    }

    return dt * (sum.array() / (2.0 * mesh.area.array())).maxCoeff();
}