#pragma once

#include "gas.h"
#include <Eigen/Dense>
#include <cmath>
#include <algorithm>
#include "host_device.h"

HD inline Eigen::Vector4d farFieldFlux(const Eigen::Vector4d& Vi, const Eigen::Vector4d& Vext, const Eigen::Vector2d& n) {
    // Steger-Warming far-field flux A+(Ui) Ui + A-(Ui) Uext per unit length (notes.md, Inlet and Outlet;
    // AA214 Ch. 8 slides 43-44; AERO-F boundflux5). Jacobian frozen at the vertex state Vi; n = unit outward normal.
    // V = [rho, u, v, p] is primitive variables

    double rho = Vi(0);
    double u = Vi(1);
    double v = Vi(2);
    double p = Vi(3);

    double c = std::sqrt(gas::gamma * p / rho);
    double vn = u * n.x() + v * n.y();
    double q2 = u * u + v * v;
    double H = gas::gamma / (gas::gamma - 1) * p / rho + 0.5 * q2;

    // A+(Ui) Ui: split flux of the waves leaving the domain
    double l0p = std::max(vn, 0.0);
    double lpp = std::max(vn + c, 0.0);
    double lmp = std::max(vn - c, 0.0);

    Eigen::Vector4d Fplus;
    Fplus << 2 * (gas::gamma - 1) * l0p + lpp + lmp,
             2 * (gas::gamma - 1) * l0p * u + lpp * (u + c * n.x()) + lmp * (u - c * n.x()),
             2 * (gas::gamma - 1) * l0p * v + lpp * (v + c * n.y()) + lmp * (v - c * n.y()),
             (gas::gamma - 1) * l0p * q2 + lpp * (H + c * vn) + lmp * (H - c * vn);
    Fplus *= rho / (2 * gas::gamma);

    // A-(Ui) Uext: waves entering the domain, carrying the exterior state
    Eigen::Vector4d Uext = prim2cons(Vext);

    double l0m = std::min(vn, 0.0);
    double lpm = std::min(vn + c, 0.0);
    double lmm = std::min(vn - c, 0.0);

    double a = l0m - 0.5 * (lpm + lmm);
    double b = 0.5 * (lmm - lpm);
    double x1 = (gas::gamma - 1) / c * (-0.5 * q2 * Uext(0) + u * Uext(1) + v * Uext(2) - Uext(3));
    double x2 = vn * Uext(0) - n.x() * Uext(1) - n.y() * Uext(2);
    double f = (a * x1 + b * x2) / c;
    double g = b * x1 + a * x2;

    Eigen::Vector4d Fminus = l0m * Uext + Eigen::Vector4d(f, u * f + n.x() * g, v * f + n.y() * g, H * f + vn * g);

    return Fplus + Fminus;
}
