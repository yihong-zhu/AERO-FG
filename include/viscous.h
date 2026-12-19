#pragma once

#include <Eigen/Dense>
#include "params.h"
#include "gas.h"

inline Eigen::Vector2d faceGradient(const Eigen::Vector2d& gradI, const Eigen::Vector2d& gradJ, double phiI, double phiJ, const Eigen::Vector2d& dx){
    double L_ij = dx.norm();
    Eigen::Vector2d t_ij = dx / L_ij;
    Eigen::Vector2d grad_phi_bar = 0.5 * (gradI + gradJ);

    return grad_phi_bar - (grad_phi_bar.dot(t_ij) - (phiJ - phiI)/L_ij) * t_ij; 
}

inline Eigen::Vector4d viscousFlux(double u, double v, const Eigen::Vector2d& gradU, const Eigen::Vector2d& gradV, const Eigen::Vector2d& gradT, const Eigen::Vector2d& n, double mu){
    double divU = gradU.x() + gradV.y();
    double tau_xx = 2 * mu * (gradU.x() - 1.0/3.0 * divU);
    double tau_xy = mu * (gradU.y() + gradV.x());
    double tau_yy = 2 * mu * (gradV.y() - 1.0/3.0 * divU);
    double tau_yx = tau_xy;

    double Cp = gas::gamma * gas::R / (gas::gamma - 1);
    double kappa = mu * Cp / gas::Pr;
    double q_x = -kappa * gradT.x();
    double q_y = -kappa * gradT.y();

    Eigen::Vector4d Fv_normal;
    Fv_normal.x() = 0;
    Fv_normal.y() = tau_xx * n.x() + tau_xy * n.y();
    Fv_normal.z() = tau_yx * n.x() + tau_yy * n.y();
    Fv_normal.w() = (tau_xx * u + tau_xy * v - q_x) * n.x() + (tau_yx * u + tau_yy * v - q_y) * n.y();

    return Fv_normal;
}