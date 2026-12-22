#pragma once

#include <Eigen/Dense>
#include "params.h"
#include "gas.h"
#include "host_device.h"

HD inline Eigen::Vector2d faceGradient(const Eigen::Vector2d& gradI, const Eigen::Vector2d& gradJ, double phiI, double phiJ, const Eigen::Vector2d& dx){
    // central difference gradient along the edge connecting nodes i and j
    // using the least squares gradients at nodes i and j, and the difference in phi values at nodes i and j
    double L_ij = dx.norm();
    Eigen::Vector2d t_ij = dx / L_ij;
    Eigen::Vector2d grad_phi_bar = 0.5 * (gradI + gradJ);

    return grad_phi_bar - (grad_phi_bar.dot(t_ij) - (phiJ - phiI)/L_ij) * t_ij; 
}

HD inline Eigen::Vector4d viscousFlux(double u, double v, const Eigen::Vector2d& gradu, const Eigen::Vector2d& gradv, const Eigen::Vector2d& gradT, const Eigen::Vector2d& n, double mu){
    double divu = gradu.x() + gradv.y();
    double tau_xx = 2 * mu * (gradu.x() - 1.0/3.0 * divu);
    double tau_xy = mu * (gradu.y() + gradv.x());
    double tau_yy = 2 * mu * (gradv.y() - 1.0/3.0 * divu);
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

// gradT = (gradP - R * T * gradRho) / (rho * R)
HD inline Eigen::Vector2d temperatureGradient(const Eigen::Vector4d& V, const Eigen::Vector2d& gradRho, const Eigen::Vector2d& gradP){
    double T = temperature(V); // computed from ideal gas law
    return (gradP - gas::R * T * gradRho) / (V(0) * gas::R);
}