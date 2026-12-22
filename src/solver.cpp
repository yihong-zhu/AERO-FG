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

    #pragma omp parallel for
    for(int n=0; n<mesh.nNode; n++){
        // right hand side of the least squares system (b_x, b_y) for node n
        Eigen::Vector4d bx = Eigen::Vector4d::Zero();
        Eigen::Vector4d by = Eigen::Vector4d::Zero();

        // We have a node2edge connectivity list, so we can loop over edges that belong to node n
        for(int k=mesh.nodeEdgeStart(n); k<mesh.nodeEdgeStart(n+1); k++){
            int e = mesh.nodeEdge(k); // edge index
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

            // build right hand side for node n
            bx += dV * dx.x();
            by += dV * dx.y();
        }

        Eigen::Matrix2d Minv_n = Eigen::Map<const Eigen::Matrix2d>(mesh.Minv.col(n).data());
        gx.col(n) = Minv_n(0,0) * bx + Minv_n(0,1) * by;
        gy.col(n) = Minv_n(1,0) * bx + Minv_n(1,1) * by;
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

    // max and min of V over each node and its neighbors (gather over the node's edges)
    #pragma omp parallel for
    for(int n=0; n<mesh.nNode; n++){
        for(int k=mesh.nodeEdgeStart(n); k<mesh.nodeEdgeStart(n+1); k++){
            int e = mesh.nodeEdge(k);
            int m; // the other end of edge e
            if (mesh.edge(0, e) == n) {
                m = mesh.edge(1, e);
            } else {
                m = mesh.edge(0, e);
            }
            Vmax.col(n) = Vmax.col(n).cwiseMax(V.col(m));
            Vmin.col(n) = Vmin.col(n).cwiseMin(V.col(m));
        }
    }

    // phi_n = min over the edges of node n of the Venkatakrishnan function for node n's increment toward M_nm.
    // Needs the complete Vmax/Vmin of node n only, so it can run after the loop above finishes
    #pragma omp parallel for
    for(int n=0; n<mesh.nNode; n++){
        double eps2 = params.K * mesh.h(n) * params.K * mesh.h(n) * params.K * mesh.h(n); // (Kh_n)^3

        for(int k=mesh.nodeEdgeStart(n); k<mesh.nodeEdgeStart(n+1); k++){
            int e = mesh.nodeEdge(k);
            int m;
            if (mesh.edge(0, e) == n) {
                m = mesh.edge(1, e);
            } else {
                m = mesh.edge(0, e);
            }

            // increment of the beta-MUSCL reconstruction from node n toward M_nm (d2i for n = i, d2j for n = j)
            Eigen::Vector4d dV = V.col(m) - V.col(n);
            Eigen::Vector2d dx = mesh.xy.col(m) - mesh.xy.col(n);
            Eigen::Vector4d d2 = (0.5 - params.beta) * dV + params.beta * (gx.col(n) * dx.x() + gy.col(n) * dx.y());

            for(int q=0; q<4; q++){
                if (d2(q) != 0) {
                    double d1;
                    if (d2(q) > 0) {
                        d1 = Vmax(q, n) - V(q, n);
                    } else {
                        d1 = Vmin(q, n) - V(q, n);
                    }
                    phi(q, n) = std::min(phi(q, n), venkata(d1, d2(q), eps2));
                }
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

    #pragma omp parallel for
    for(int n=0; n<mesh.nNode; n++){
        for(int k=mesh.nodeEdgeStart(n); k<mesh.nodeEdgeStart(n+1); k++){
            int e = mesh.nodeEdge(k);
            if(mesh.edge(0, e) == n){
                r.col(n) += F.col(e); // flux leaves node n
            }else{
                r.col(n) -= F.col(e); // flux enters node n
            }
        }
    }
}

// void Solver::addBoundaryFluxes(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& r) const {
//     // per half-edge flux in parallel, then accumulate
//     Eigen::Matrix4Xd Fb(4, mesh.nBFace);
//     #pragma omp parallel for
//     for(int b=0; b<mesh.nBFace; b++){
//         int i = mesh.bNode(b);
//         Eigen::Vector2d nub = mesh.bNu.col(b);
//         double len = nub.norm();

//         if(mesh.bType(b) == Wall){ // wall boundary
//             Fb.col(b) = Eigen::Vector4d(0, V(3, i) * nub.x(), V(3, i) * nub.y(), 0); // wall flux carries pressure only
//         }else if(mesh.bType(b) == Inlet){
//             Fb.col(b) = farFieldFlux(V.col(i), V_inlet, nub/len) * len;
//         }else if(mesh.bType(b) == Outlet){
//             // pressure outlet: only the back pressure comes from outside (the one incoming acoustic wave);
//             // rho, u, v of the exterior state are the vertex's own, so a boundary layer leaves undisturbed
//             Eigen::Vector4d Vext = V.col(i);
//             Vext(3) = p_outlet; // set the exterior pressure to the specified outlet pressure
//             Fb.col(b) = farFieldFlux(V.col(i), Vext, nub/len) * len;
//         }
//     }

//     // Now we have the fluxes for each boundary half-edge, we need to accumulate them to the corresponding nodes
//     for(int b=0; b<mesh.nBFace; b++){
//         int i = mesh.bNode(b);
//         r.col(i) += Fb.col(b);
//     }
// }

void Solver::addBoundaryFluxes(const Eigen::Matrix4Xd& V, Eigen::Matrix4Xd& r) const {
    Eigen::Matrix4Xd Fb(4, mesh.nBFace); // flux at boundary face
    
    #pragma omp parallel for
    for(int b=0; b<mesh.nBFace; b++){
        int i = mesh.bNode(b);
        Eigen::Vector2d nub = mesh.bNu.col(b);
        double len = nub.norm();

        if(mesh.bType(b) == Wall){ // wall boundary
            Fb.col(b) = Eigen::Vector4d(0, V(3, i) * nub.x(), V(3, i) * nub.y(), 0); // wall flux carries pressure only
        }else if(mesh.bType(b) == Inlet){
            Fb.col(b) = farFieldFlux(V.col(i), V_inlet, nub/len) * len;
        }else if(mesh.bType(b) == Outlet){
            // pressure outlet: only the back pressure comes from outside (the one incoming acoustic wave);
            // rho, u, v of the exterior state are the vertex's own, so a boundary layer leaves undisturbed
            Eigen::Vector4d Vext = V.col(i);
            Vext(3) = p_outlet; // set the exterior pressure to the specified outlet pressure
            Fb.col(b) = farFieldFlux(V.col(i), Vext, nub/len) * len;
        }
    }

    // Now we have the fluxes for each boundary half-edge, we need to accumulate them to the corresponding nodes
    #pragma omp parallel for
    for(int i=0; i<mesh.nNode; i++){
        for(int k=mesh.nodeBFaceStart(i); k<mesh.nodeBFaceStart(i+1); k++){
            r.col(i) += Fb.col(mesh.nodeBFace(k));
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
         << "p_outlet = " << p_outlet << "\n";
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