#pragma once

#include<Eigen/Dense>

enum BcType { Wall, FarField };                          // wall: no-slip if mu > 0, slip if mu = 0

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

    // Constructor
    Mesh(const Eigen::Matrix2Xd& xy, const Eigen::Matrix3Xi& tri, const Eigen::Matrix2Xi& bEdge, const Eigen::VectorXi& bEdgeType, bool weightedLsq = false);

private:
    void buildDualCells();
    void buildBoundary(const Eigen::Matrix2Xi& bEdge, const Eigen::VectorXi& bEdgeType);
    void buildLeastSquares(bool weightedLsq);
};
