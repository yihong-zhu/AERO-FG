#pragma once

#include "host_device.h"

HD inline double venkata(double d1, double d2, double eps2){
    // assume d2 \neq 0, so we reach this function call
    double num = d1*d1 + 2*d1*d2 + eps2;
    double den = d1*d1 + 2*d2*d2 + d1*d2 + eps2;

    return num / den;
}