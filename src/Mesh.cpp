#include "Mesh.h"

#include <iostream>
#include <map>
#include <utility>
#include <algorithm>
#include <cmath>

Mesh::Mesh(const Eigen::Matrix2Xd& xy, const Eigen::Matrix3Xi& tri, const Eigen::Matrix2Xi& bEdge, const Eigen::VectorXi& bEdgeType, bool weightedLsq) : xy(xy), tri(tri) {
    nNode = xy.cols();
    nBFace = 2 * bEdge.cols();
    nEdge = (3*tri.cols() + bEdge.cols()) / 2;

    // Set everything else to zero
    area.setZero(nNode);
    nu.setZero(2, nEdge);
    isWall.setZero(nNode);
    Minv.setZero(4, nNode);

    edge.resize(2, nEdge);

    buildDualCells();
    buildLeastSquares(weightedLsq);
    buildBoundary(bEdge, bEdgeType);
}

void Mesh::buildDualCells() {
    std::map<std::pair<int, int>, int> edgeId; // (min, max) vertex pair -> edge index
    int nFound = 0; // number of edges found so far, also an index for the edges

    // 1. edges, dual-cell areas, nu
    for (int t = 0; t < tri.cols(); t++) { // for each triangle
        // indices of the vertices of the current triangle
        int tri0 = tri(0, t);
        int tri1 = tri(1, t);
        int tri2 = tri(2, t);

        // compute the area of the current triangle
        Eigen::Vector2d p0 = xy.col(tri0) - xy.col(tri2);
        Eigen::Vector2d p1 = xy.col(tri1) - xy.col(tri2);
        
        double abs_area = 0.5 * std::abs(p0.x() * p1.y() - p0.y() * p1.x());
        area(tri0) += abs_area / 3;
        area(tri1) += abs_area / 3;
        area(tri2) += abs_area / 3;

        // compute the centroid of the current triangle
        Eigen::Vector2d G = (xy.col(tri0) + xy.col(tri1) + xy.col(tri2)) / 3.0;

        for(int k=0; k<3; k++){
            // k = 0: p = tri(0, t), q = tri(1, t)
            // k = 1: p = tri(1, t), q = tri(2, t)
            // k = 2: p = tri(2, t), q = tri(0, t)

            // (p, q) is the current edge being processed
            int p = tri(k, t); 
            int q = tri((k + 1) % 3, t);

            std::pair<int, int> key;
            key = std::make_pair(std::min(p, q), std::max(p, q));

            if(edgeId.count(key) == 0) { // if the edge has not been found before
                edgeId[key] = nFound; // edgeId maps key to an edge index
                edge(0, nFound) = key.first; // index of first vertex of the edge
                edge(1, nFound) = key.second; // index of second vertex of the edge
                nFound++;
            }

            int e = edgeId[key]; // index of the current edge in the edge array

            // nu computation
            int i = edge(0, e); // index of first vertex of the current edge
            int j = edge(1, e); // index of second vertex of the current edge

            Eigen::Vector2d Mij = 0.5 * (xy.col(i) + xy.col(j)); // midpoint of the current edge
            Eigen::Vector2d facet = G - Mij; // vector from M_ij to G
            Eigen::Vector2d n;
            n.x() = facet.y();
            n.y() = -facet.x();

            // ensure the normal vector points in the correct direction
            if(n.dot(xy.col(j) - xy.col(i)) < 0) {
                n = -n;
            }

            nu.col(e) += n;
        }
    }

    // diameter of a circle with the same area as the dual cell (local mesh size)
    h = (4.0 * area/M_PI).cwiseSqrt();
}

void Mesh::buildLeastSquares(bool weightedLsq) {
    // loop over edges
    for(int e=0; e<nEdge; e++) { // for each edge
        int i = edge(0, e);
        int j = edge(1, e);
        Eigen::Vector2d dx = xy.col(j) - xy.col(i);
        double dx_norm = dx.norm();
        double dx_norm4 = dx_norm * dx_norm * dx_norm * dx_norm;

        double w2;
        if(weightedLsq) {
            w2 = 1.0 / dx_norm4;
        } else {
            w2 = 1.0;
        }

        // compute the contribution to the least squares matrix for node i
        Eigen::Matrix2d dM = w2 * dx * dx.transpose();
        
        // accumulate the contributions to the least squares matrix for node i
        // Minv is 4 x nNode, so each column is the Minv matrix for one node, stored in column-major order
        // Minv(0, i) += dM(0, 0);
        // Minv(1, i) += dM(1, 0);
        // Minv(2, i) += dM(0, 1);
        // Minv(3, i) += dM(1, 1);

        Eigen::Map<Eigen::Matrix2d> (Minv.col(i).data()) += dM; // accumulate the contributions to the least squares matrix for node i
        Eigen::Map<Eigen::Matrix2d> (Minv.col(j).data()) += dM; // accumulate the contributions to the least squares matrix for node j
    }

    // loop over nodes and invert each 2x2 M matrix to get Minv
    for(int i=0; i<nNode; i++) {
        Eigen::Map<Eigen::Matrix2d> Mi(Minv.col(i).data());   // view column i as a 2x2 matrix
        Eigen::Matrix2d M = Mi;                               // copy before overwriting
        Mi = M.inverse();
    }
}

void Mesh::buildBoundary(const Eigen::Matrix2Xi& bEdge, const Eigen::VectorXi& bEdgeType) {
    bNode.resize(nBFace);
    bNu.resize(2, nBFace);
    bType.resize(nBFace);
    
    // loop over boundary edges
    for(int k=0; k<bEdge.cols(); k++){ // for each boundary edge
        // (p, q) is the current boundary edge being processed
        int p = bEdge(0, k); // index of the first vertex of the current boundary edge
        int q = bEdge(1, k); // index of the second vertex of the current boundary edge

        Eigen::Vector2d d = xy.col(q) - xy.col(p); // vector from p to q
        Eigen::Vector2d n(0.5 * d.y(), -0.5 * d.x()); // outward unit normal times half the edge length

        // assign the boundary half-edge to the vertices
        bNode(2*k) = p;
        bNode(2*k+1) = q;
        bNu.col(2*k) = n;
        bNu.col(2*k+1) = n;
        bType(2*k) = bEdgeType(k);
        bType(2*k+1) = bEdgeType(k);

        // update isWall for the vertices
        if(bEdgeType(k) == Wall) {
            isWall(p) = 1;
            isWall(q) = 1;
        }
    }
}