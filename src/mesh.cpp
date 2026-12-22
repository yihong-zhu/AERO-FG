#include "mesh.h"

#include <iostream>
#include <map>
#include <utility>
#include <algorithm>
#include <cmath>
#include <fstream>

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
    buildNode2Edge();
    buildBoundary(bEdge, bEdgeType);
    buildNode2BFace();
    buildLeastSquares(weightedLsq);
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

void Mesh::buildNode2Edge() {
    // count the number of edges connected to each node
    nodeEdgeStart.setZero(nNode + 1);
    for(int e = 0; e < nEdge; e++) {
        // get nodes i and j of the edge
        int i = edge(0, e);
        int j = edge(1, e);

        // increment the count of edges for nodes i and j
        nodeEdgeStart(i + 1)++;
        nodeEdgeStart(j + 1)++;
    }

    for(int n=0; n<nNode; n++){
        nodeEdgeStart(n + 1) += nodeEdgeStart(n); // cumulative sum to get starting indices
    }

    nodeEdge.resize(2 * nEdge);
    Eigen::VectorXi next = nodeEdgeStart.head(nNode); // next index to fill for each node
    for(int e=0; e<nEdge; e++){
        int i = edge(0, e);
        int j = edge(1, e);

        nodeEdge(next(i)) = e; // add edge index to node i's list
        nodeEdge(next(j)) = e; // add edge index to node j's list

        // next(i)++ and next(j)++ also increment the next index for nodes i and j
        next(i)++;
        next(j)++;
    }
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

void Mesh::buildNode2BFace() {
    // build node-to-boundary-face connectivity list (CSR)
    // mirror the node-to-edge-face connectivity list (CSR)

    // count the number of boundary faces connected to each node
    nodeBFaceStart.setZero(nNode + 1);
    for(int b = 0; b < nBFace; b++) {
        int i = bNode(b);
        // increment the count of edges for boundary faces of node i
        nodeBFaceStart(i + 1)++;
    }

    for(int i=0; i<nNode; i++){
        nodeBFaceStart(i + 1) += nodeBFaceStart(i); // cumulative sum to get starting indices
    }

    nodeBFace.resize(nBFace);
    Eigen::VectorXi next = nodeBFaceStart.head(nNode); // next index to fill for each node
    for(int b=0; b<nBFace; b++){
        int i = bNode(b);
        nodeBFace(next(i)) = b;
        next(i)++;
    }
}

// Triangulates a structured nx x ny node grid with nodes numbered k = j*nx + i (any coordinates in xy):
// two triangles per quad (k, k+1, k+nx+1, k+nx), boundary edges counterclockwise (domain on the left),
// each boundary edge typed by bcOf at its midpoint. Shared by rectangularMesh and rampMesh.
static Mesh meshFromStructuredGrid(const Eigen::Matrix2Xd& xy, int nx, int ny, bool alternateDiagonals,
                           std::function<BcType(double, double)> bcOf, bool weightedLsq) {
    Eigen::Matrix3Xi tri(3, 2 * (nx - 1) * (ny - 1));
    Eigen::Matrix2Xi bEdge(2, 2 * (nx - 1) + 2 * (ny - 1));
    Eigen::VectorXi bEdgeType(2 * (nx - 1) + 2 * (ny - 1));

    // triangles, two per quad with corners k, k+1, k+nx+1, k+nx
    int t = 0;
    for (int j = 0; j < ny - 1; j++) {
        for (int i = 0; i < nx - 1; i++) {
            int k = j * nx + i;
            if (alternateDiagonals && (i + j) % 2 == 1) {
                // diagonal k+1 -> k+nx
                tri.col(t) << k, k + 1, k + nx;
                tri.col(t + 1) << k + 1, k + nx + 1, k + nx;
            } else {
                // diagonal k -> k+nx+1
                tri.col(t) << k, k + 1, k + nx + 1;
                tri.col(t + 1) << k, k + nx + 1, k + nx;
            }
            t += 2;
        }
    }

    // boundary edges, counterclockwise (domain on the left): bottom, right, top, left
    int b = 0;
    for (int i = 0; i < nx - 1; i++) {
        bEdge.col(b) << i, i + 1;
        b++;
    }
    for (int j = 0; j < ny - 1; j++) {
        bEdge.col(b) << j * nx + nx - 1, (j + 1) * nx + nx - 1;
        b++;
    }
    for (int i = nx - 1; i > 0; i--) {
        bEdge.col(b) << (ny - 1) * nx + i, (ny - 1) * nx + i - 1;
        b++;
    }
    for (int j = ny - 1; j > 0; j--) {
        bEdge.col(b) << j * nx, (j - 1) * nx;
        b++;
    }

    for (int k = 0; k < bEdge.cols(); k++) {
        Eigen::Vector2d mid = 0.5 * (xy.col(bEdge(0, k)) + xy.col(bEdge(1, k)));
        bEdgeType(k) = bcOf(mid.x(), mid.y());
    }

    return Mesh(xy, tri, bEdge, bEdgeType, weightedLsq);
}

Mesh rectangularMesh(double x0, double x1, double y0, double y1, int nx, int ny, double yStretch,
                     bool alternateDiagonals, std::function<BcType(double, double)> bcOf,
                     bool weightedLsq) {
    // y levels. Uniform uses the old rectangleNodes formula so the shock-tube mesh matches
    // it bit for bit; stretched uses spacings dy0 * yStretch^j, with dy0 chosen so they sum to y1 - y0.
    Eigen::VectorXd y(ny);
    if (yStretch == 1.0) {
        for (int j = 0; j < ny; j++) {
            y(j) = y0 + (y1 - y0) * j / (ny - 1);
        }
    } else {
        double dy = (y1 - y0) * (yStretch - 1) / (std::pow(yStretch, ny - 1) - 1);
        y(0) = y0;
        for (int j = 1; j < ny; j++) {
            y(j) = y(j - 1) + dy;
            dy *= yStretch;
        }
        y(ny - 1) = y1;   // remove accumulated round-off so the top edge lies exactly on y1
    }

    // nodes, numbered k = j*nx + i
    Eigen::Matrix2Xd xy(2, nx * ny);
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            xy.col(j * nx + i) << x0 + (x1 - x0) * i / (nx - 1), y(j);
        }
    }

    return meshFromStructuredGrid(xy, nx, ny, alternateDiagonals, bcOf, weightedLsq);
}

Mesh rampMesh(int nx, int ny, double r, bool alternateDiagonals,
              std::function<BcType(double, double)> bcOf, bool weightedLsq) {
    // AA214 final-exam GridGen.m with 0-based indices: nx x ny cells on [0, 4] x [0, 1.5].
    // x-spacing varies linearly from dx (inlet) to r*dx (outlet), with dx such that the spacings sum to 4
    const double length = 4.0;
    const double height = 1.5;
    const double rampStart = 0.5;
    const double rampAngle = 8.0 * M_PI / 180.0;

    Eigen::VectorXd x(nx + 1);
    double dx = length / (nx - (nx + 1) / 2.0 * (1 - r));
    x(0) = 0.0;
    for (int i = 1; i <= nx; i++) {
        x(i) = x(i - 1) + dx * (1 - i * (1 - r) / nx);
    }

    // uniform y levels, then each column squeezed linearly between the ramp surface and the flat top
    Eigen::Matrix2Xd xy(2, (nx + 1) * (ny + 1));
    for (int j = 0; j <= ny; j++) {
        double yj = height * j / ny;
        for (int i = 0; i <= nx; i++) {
            double yBottom = 0.0;
            if (x(i) >= rampStart) {
                yBottom = (x(i) - rampStart) * std::tan(rampAngle);
            }
            xy.col(j * (nx + 1) + i) << x(i), yj + yBottom * (1 - yj / height);
        }
    }

    return meshFromStructuredGrid(xy, nx + 1, ny + 1, alternateDiagonals, bcOf, weightedLsq);
}

void Mesh::writeMesh(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file){
        std::cerr << "cannot open " << filename << "\n"; 
        return; 
    }
    int nTri = tri.cols();
    file.write(reinterpret_cast<const char*>(&nNode), sizeof(int));
    file.write(reinterpret_cast<const char*>(&nTri), sizeof(int));
    file.write(reinterpret_cast<const char*>(xy.data()), xy.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(tri.data()), tri.size() * sizeof(int));
}