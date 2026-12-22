#pragma once
#include "mesh.h"

struct MeshGPU {
    int nNode, nEdge, nBFace;
    double* xy;          // 2 x nNode
    double* area;        // nNode
    double* h;           // nNode
    double* Minv;        // 4 x nNode
    int* edge;           // 2 x nEdge
    double* nu;          // 2 x nEdge
    int* bNode;          // nBFace
    double* bNu;         // 2 x nBFace
    int* bType;          // nBFace
    char* isWall;        // nNode
    int* nodeEdgeStart;  // nNode + 1
    int* nodeEdge;       // 2 nEdge
    int* nodeBFaceStart; // nNode + 1
    int* nodeBFace;      // nBFace
};

MeshGPU uploadMesh(const Mesh& mesh);
void freeMeshGPU(MeshGPU& meshGPU);