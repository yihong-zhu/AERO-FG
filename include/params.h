#pragma once

namespace gas {
    // gas properties
    constexpr double gamma = 1.4; // ratio of specific heats
    constexpr double R = 287.0; // specific gas constant [J/(kg*K)]
    constexpr double Pr = 0.72; // Prandtl number, mu*Cp/k
};

struct Params{
    // viscosity
    double mu = 0.0; // dynamic viscosity [Pa*s], mu=0 means inviscid flow (Euler)

    // spatial scheme
    bool secondOrder = true; // second-order scheme if true, first-order (constant reconstruction) if false, also no limiter for first-order scheme
    double beta = 1.0/3.0; // upwind parameter, like in AERO-F
    bool useLimiter = true; // apply Venkatakrishnan limiter if true, no limiter if false
    double K = 0.1; // Venkatakrishnan constant, K = 0.1 like in AERO-F
    bool weightedLsq = false; // weighted least squares if true, unweighted if false
    bool entropyFix = false; // entropy fix for Roe flux if true (acoustic waves only, not applied to contact discontinuities), no entropy fix if false

    // time integration: RK2 with fixed dt, last step shortened to land on T;
    double dt = 1e-5; // time step size [s]
    double T = 0.01; // final time [s]
};