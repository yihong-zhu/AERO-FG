#include "Mesh.h"

#include <iostream>

int main() {
    std::function<BcType(double, double)> bcOf = [](double x, double y) {
        if (y == 0) {
            return Wall;
        } else {
            return FarField;
        }
    };

    Mesh rect = rectangularMesh(0, 3, 0, 1, 13, 7, 1.3, true, bcOf, true);

    rect.writeMesh("output/rectangularMesh.bin");

    return 0;
}
