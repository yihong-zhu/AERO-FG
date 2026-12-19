#include "Mesh.h"

#include <iostream>

int main() {
    // Unit square split along the diagonal 0-2:
    //   3 --- 2
    //   |   / |
    //   |  /  |
    //   | /   |
    //   0 --- 1
    // Expected: area = (1/3, 1/6, 1/3, 1/6), nEdge = 5, nu_02 = (1/3, 1/3)
    Eigen::Matrix2Xd xy(2, 4);
    xy << 0, 1, 1, 0,          // x of nodes 0..3
          0, 0, 1, 1;          // y of nodes 0..3

    Eigen::Matrix3Xi tri(3, 2);
    tri << 0, 0,               // each column is a triangle: {0,1,2}, {0,2,3}
           1, 2,
           2, 3;

    Eigen::Matrix2Xi bEdge(2, 4);
    bEdge << 0, 1, 2, 3,       // each column is a boundary edge, counterclockwise
             1, 2, 3, 0;

    Eigen::VectorXi bEdgeType(4);
    bEdgeType << Wall, Wall, Wall, Wall;

    Mesh mesh(xy, tri, bEdge, bEdgeType);

    std::cout << "====================" << std::endl;
    std::cout << "nNode = " << mesh.nNode << ", nEdge = " << mesh.nEdge << ", nBFace = " << mesh.nBFace << std::endl;
    std::cout << "area  = " << mesh.area.transpose() << "   (sum = " << mesh.area.sum() << ")" << std::endl;
    for (int e = 0; e < mesh.nEdge; e++) {
        std::cout << "edge " << e << ": [" << mesh.edge(0, e) << ", " << mesh.edge(1, e) << "]"
                  << "  nu = " << mesh.nu.col(e).transpose() << std::endl;
    }

    // Expected: h = sqrt(4 |C_i| / pi) = (0.6515, 0.4607, 0.6515, 0.4607)
    std::cout << "h     = " << mesh.h.transpose() << std::endl;

    // Expected: b = 0,1 -> (0, -0.5); 2,3 -> (0.5, 0); 4,5 -> (0, 0.5); 6,7 -> (-0.5, 0)
    //           bNode = 0 1 1 2 2 3 3 0, bType all Wall (0), isWall = 1 1 1 1
    for (int b = 0; b < mesh.nBFace; b++) {
        std::cout << "half-edge " << b << ": bNode = " << mesh.bNode(b) << ", bType = " << mesh.bType(b)
                  << "  bNu = " << mesh.bNu.col(b).transpose() << std::endl;
    }
    std::cout << "isWall = " << mesh.isWall.cast<int>().transpose() << std::endl;

    // Closure: for each dual cell, sum of outward length-weighted normals must vanish
    Eigen::Matrix2Xd closure = Eigen::Matrix2Xd::Zero(2, mesh.nNode);
    for (int e = 0; e < mesh.nEdge; e++) {
        closure.col(mesh.edge(0, e)) += mesh.nu.col(e);
        closure.col(mesh.edge(1, e)) -= mesh.nu.col(e);
    }
    for (int b = 0; b < mesh.nBFace; b++) {
        closure.col(mesh.bNode(b)) += mesh.bNu.col(b);
    }
    std::cout << "closure (each column should be ~1e-16) =\n" << closure << std::endl;
    std::cout << "max |closure| = " << closure.cwiseAbs().maxCoeff() << std::endl;

    // Minv, column i = M_i^{-1} in column-major order (a, b, c, d) <-> [a c; b d]
    // Expected, ordinary (w = 1):  nodes 0, 2 -> ( 0.667, -0.333, -0.333,  0.667); nodes 1, 3 -> (1, 0, 0, 1)
    // Expected, weighted (w = 1/|dx|^2): nodes 0, 2 -> ( 0.833, -0.167, -0.167,  0.833); nodes 1, 3 -> (1, 0, 0, 1)
    Mesh meshWeighted(xy, tri, bEdge, bEdgeType, true);
    for (int i = 0; i < mesh.nNode; i++) {
        std::cout << "node " << i << ": Minv ordinary = " << mesh.Minv.col(i).transpose()
                  << "   weighted = " << meshWeighted.Minv.col(i).transpose() << std::endl;
    }

    // Least squares must reproduce the gradient of a linear field exactly at every node (incl. boundary)
    Eigen::Vector2d gradExact(2.0, -3.0);
    Eigen::VectorXd phi = 1.5 + (gradExact.transpose() * xy).array();
    for (const Mesh* m : {&mesh, &meshWeighted}) {
        Eigen::Matrix2Xd rhs = Eigen::Matrix2Xd::Zero(2, m->nNode);
        for (int e = 0; e < m->nEdge; e++) {
            int i = m->edge(0, e);
            int j = m->edge(1, e);
            Eigen::Vector2d dx = xy.col(j) - xy.col(i);
            double w2 = 1.0;
            if (m == &meshWeighted) {
                w2 = 1.0 / (dx.squaredNorm() * dx.squaredNorm());
            }
            rhs.col(i) += w2 * (phi(j) - phi(i)) * dx;   // dx_ji = -dx_ij and phi_i - phi_j flip together
            rhs.col(j) += w2 * (phi(j) - phi(i)) * dx;
        }
        double maxErr = 0.0;
        for (int i = 0; i < m->nNode; i++) {
            Eigen::Map<const Eigen::Matrix2d> Mi(m->Minv.col(i).data());
            maxErr = std::max(maxErr, (Mi * rhs.col(i) - gradExact).cwiseAbs().maxCoeff());
        }
        std::cout << "linear-field gradient, max error = " << maxErr << std::endl;
    }

    return 0;
}
