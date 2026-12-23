#pragma once

#include <Eigen/Dense>
#include "gas.h"
#include <algorithm>
#include "host_device.h"

HD inline Eigen::Vector4d roeFlux(const Eigen::Vector4d& VL, const Eigen::Vector4d& VR, const Eigen::Vector2d& n, bool entropyFix = false) {
    // V = [rho, u, v, p] is primitive variables

    Eigen::Vector3d wL, wR;

    double rhoL = VL(0);
    double unL = VL(1)*n.x() + VL(2)*n.y();
    double pL = VL(3);
    double utL = VL(1) - unL*n.x();
    double vtL = VL(2) - unL*n.y();

    double rhoR = VR(0);
    double unR = VR(1)*n.x() + VR(2)*n.y();
    double pR = VR(3);
    double utR = VR(1) - unR*n.x();
    double vtR = VR(2) - unR*n.y();

    wL << rhoL, rhoL * unL, pL / (gas::gamma - 1) + 0.5 * rhoL * unL * unL;
    wR << rhoR, rhoR * unR, pR / (gas::gamma - 1) + 0.5 * rhoR * unR * unR;

    double hL = (gas::gamma/(gas::gamma-1))*pL/rhoL + 0.5*unL*unL;
    double hR = (gas::gamma/(gas::gamma-1))*pR/rhoR + 0.5*unR*unR;

    double rhoL_sqrt = std::sqrt(rhoL);
    double rhoR_sqrt = std::sqrt(rhoR);

    double vn_tilde = (rhoL_sqrt * unL + rhoR_sqrt * unR) / (rhoL_sqrt + rhoR_sqrt);
    double h_tilde = (rhoL_sqrt * hL + rhoR_sqrt * hR) / (rhoL_sqrt + rhoR_sqrt);
    double c_tilde = std::sqrt((gas::gamma-1)*(h_tilde - 0.5*vn_tilde*vn_tilde));

    double lambda1 = vn_tilde + c_tilde;
    double lambda2 = vn_tilde;
    double lambda3 = vn_tilde - c_tilde;

    Eigen::Matrix3d R;
    R << 1,                           1,                            1,
        vn_tilde + c_tilde,          vn_tilde,                     vn_tilde - c_tilde,
        h_tilde + vn_tilde * c_tilde, 0.5 * vn_tilde * vn_tilde,   h_tilde - vn_tilde * c_tilde;

    double g = (gas::gamma - 1) / (c_tilde * c_tilde);
    Eigen::Matrix3d Rinv;

    Rinv << 0.25 * g * vn_tilde * vn_tilde - 0.5 * vn_tilde / c_tilde, 1/(2*c_tilde) - 0.5 * g * vn_tilde, 0.5 * g, 
            1 - g * vn_tilde * vn_tilde/2, g * vn_tilde, -g,
            0.25 * g * vn_tilde * vn_tilde + 0.5 * vn_tilde / c_tilde, -1/(2*c_tilde) - 0.5 * g * vn_tilde, 0.5 * g;

    // Eigen::Vector3d dxi = Rinv * (wR - wL);

    // need to write out dxi explicitly for cpu and gpu numbers to match bitwise
    // dxi = Rinv * (wR - wL), written out so the summation order is fixed by the source. Eigen's SSE product
    // (g++ host code) and its scalar path (device code) add the 3 terms in different orders, so results
    // differed in the last bit and the CPU and GPU solvers were not bit-identical.
    Eigen::Vector3d dw = wR - wL;
    Eigen::Vector3d dxi;
    for(int k = 0; k < 3; k++){
        dxi(k) = Rinv(k, 0) * dw(0) + Rinv(k, 1) * dw(1) + Rinv(k, 2) * dw(2);
    }

    Eigen::Vector3d w_star;
    Eigen::Vector3d wLstar = wL + dxi(2) * R.col(2);
    Eigen::Vector3d wRstar = wR - dxi(0) * R.col(0);

    double cL = std::sqrt(gas::gamma * pL / rhoL);
    double cR = std::sqrt(gas::gamma * pR / rhoR);
    double delta3 = std::max({0.0, lambda3 - (unL - cL), (unR - cR) - lambda3});
    double delta1 = std::max({0.0, lambda1 - (unL + cL), (unR + cR) - lambda1});

    if(lambda2 > 0){ 
        if(entropyFix && std::abs(lambda3) < delta3){
            w_star = wL + 0.5 * dxi(2) * R.col(2);
        }else if(lambda3 > 0){
            w_star = wL;
        }else{
            w_star = wLstar;
        }
    }else{
        if(entropyFix && std::abs(lambda1) < delta1){
            w_star = wR - 0.5 * dxi(0) * R.col(0);
        }else if(lambda1 > 0){
            w_star = wRstar;
        }else{
            w_star = wR;
        }
    }

    double rho_star = w_star(0);
    double u_star = w_star(1)/w_star(0) * n.x() + 0.5 * (utL + utR);
    double v_star = w_star(1)/w_star(0) * n.y() + 0.5 * (vtL + vtR);
    double p_star = (gas::gamma - 1) * (w_star(2) - 0.5 * w_star(1) * w_star(1) / w_star(0));

    Eigen::Vector4d V_star(rho_star, u_star, v_star, p_star);
    return normalFlux(V_star, n);
}