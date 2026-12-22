#pragma once

#include "params.h"
#include <Eigen/Dense>
#include "host_device.h"

// V = (rho, u, v, p) 
// U = (rho, rho u, rho v, rho E)

HD inline Eigen::Vector4d prim2cons(const Eigen::Vector4d& V){
    double rho = V(0);
    double u = V(1);
    double v = V(2);
    double p = V(3);

    double rhoE = p/(gas::gamma-1) + 0.5*rho*(u*u + v*v);

    return Eigen::Vector4d(rho, rho*u, rho*v, rhoE);
}

HD inline Eigen::Vector4d cons2prim(const Eigen::Vector4d& U){
    double rho = U(0);
    double u = U(1)/rho;
    double v = U(2)/rho;
    double rhoE = U(3);

    double p = (gas::gamma-1)*(rhoE - 0.5*rho*(u*u + v*v));

    return Eigen::Vector4d(rho, u, v, p);
}

HD inline double temperature(const Eigen::Vector4d& V){
    double rho = V(0);
    double p = V(3);

    return p/(rho*gas::R);
}

HD inline Eigen::Vector4d normalFlux(const Eigen::Vector4d& V, const Eigen::Vector2d& n){
    // computes F \cdot n
    double rho = V(0);
    double u = V(1);
    double v = V(2);
    double p = V(3);

    double un = u*n.x() + v*n.y();
    double rhoE = p/(gas::gamma-1) + 0.5*rho*(u*u + v*v);

    return Eigen::Vector4d(rho*un, rho*u*un + p*n.x(), rho*v*un + p*n.y(), (rhoE+p)*un);
}