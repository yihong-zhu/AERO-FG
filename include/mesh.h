#pragma once

#include <Eigen/Dense>
#include <functional>
#include <string>

enum BcType { Wall, Inlet, Outlet };                     // wall: no-slip if mu > 0, slip if mu = 0

class Mesh {
public:
    int nNode, nEdge, nBFace;                            // nBFace = 2 * number of boundary edges (half-edges)

    // vertices and primal triangles
    Eigen::Matrix2Xd xy;                                 // vertex coordinates (x,y), 2 x nNode
    Eigen::Matrix3Xi tri;                                // each column is a triangle, 3 x nTri

    // dual cells
    Eigen::VectorXd area;                                // |C_i| = sum over attached triangles of |tri| / 3, nNode x 1
    Eigen::VectorXd h;                                   // h_i = sqrt(4 |C_i| / pi), for the time-step limits nNode x 1
                                                         // h_i is the local mesh size for the dual cell C_i

    // interior edges, oriented i -> j with i < j
    Eigen::Matrix2Xi edge;                               // each column is an edge, 2 x nEdge
    Eigen::Matrix2Xd nu;                                 // \tilde\nu_ij = l1 nu1 + l2 nu2 (NOT normalized), points i -> j

    // boundary half-edges: each boundary edge gives half of itself to each end vertex
    Eigen::VectorXi bNode;                               // vertex owning the half-edge
    Eigen::Matrix2Xd bNu;                                // outward unit normal times l_b (half the edge length)
    Eigen::VectorXi bType;                               // type of each boundary half-edge, nBFace x 1
    Eigen::Matrix<char, Eigen::Dynamic, 1> isWall;       // per vertex: 1 if it owns a wall half-edge, nNode x 1

    // least squares
    Eigen::Matrix4Xd Minv;                               // M_i^{-1}, M_i = sum_j w_ij^2 dx_ij dx_ij^T, 4 x nNode

    // node-to-edge connectivity list (CSR)
    Eigen::VectorXi nodeEdgeStart;                       // nNode + 1
    Eigen::VectorXi nodeEdge;                            // 2 nEdge
    Eigen::VectorXi nodeBFaceStart;                      // nNode + 1
    Eigen::VectorXi nodeBFace;                           // nBFace

    // Constructor
    Mesh(const Eigen::Matrix2Xd& xy, const Eigen::Matrix3Xi& tri, const Eigen::Matrix2Xi& bEdge, const Eigen::VectorXi& bEdgeType, bool weightedLsq = false);

    // write mesh to file (for debugging)
    void writeMesh(const std::string& filename) const;

private:
    void buildDualCells();
    void buildNode2Edge();
    void buildBoundary(const Eigen::Matrix2Xi& bEdge, const Eigen::VectorXi& bEdgeType);
    void buildNode2BFace();
    void buildLeastSquares(bool weightedLsq);
};

// Structured nx x ny nodes on [x0, x1] x [y0, y1], numbered k = j*nx + i, each quad split into two triangles.
// yStretch: ratio of successive y-spacings (1 = uniform, > 1 clusters nodes toward y0).
// alternateDiagonals: false splits every quad along k -> k+nx+1 (as the old medianDualGrid);
//                     true flips the diagonal on every other quad (checkerboard).
// bcOf(xMid, yMid): type of each boundary edge from its midpoint.
Mesh rectangularMesh(double x0, double x1, double y0, double y1, int nx, int ny, double yStretch,
                     bool alternateDiagonals, std::function<BcType(double, double)> bcOf,
                     bool weightedLsq = false);

// AA214 final-exam ramp channel (GridGen.m): nx x ny CELLS ((nx+1) x (ny+1) nodes) on x in [0, 4], flat top at
// y = 1.5, bottom flat up to x = 0.5 and then rising at 8 degrees; each column squeezed linearly.
// r: x-spacing ratio as in GridGen (1 = uniform): spacings dx (1 - i (1 - r) / nx), i = 1..nx, so the last
//    spacing is r dx and last/first = r / (1 - (1 - r) / nx). Quads triangulated as in rectangularMesh.
Mesh rampMesh(int nx, int ny, double r, bool alternateDiagonals, std::function<BcType(double, double)> bcOf,
              bool weightedLsq = false);
