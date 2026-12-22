#include "mesh_gpu.h"
#include "cuda_check.h"

template <typename T>
static T* toDevice(const T* host, int n){
    /*
    Allocate n elements on the device, and copy them to device from host. 
    Return the device pointer so it can be assigned to some struct. 
    */

    T* d; // pointer to device quantity
    CHECK_CUDA(cudaMalloc(&d, n*sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d, host, n*sizeof(T), cudaMemcpyHostToDevice));

    return d;
}

MeshGPU uploadMesh(const Mesh& mesh){
    /*
    Copy the mesh arrays the kernels need to the GPU, in the same column-major layout as Eigen.

    Inputs:
        mesh (Mesh): mesh built on the host.

    Outputs:
        MeshGPU: sizes on the host, device pointers to the mesh arrays.
    */

    MeshGPU meshGPU;
    meshGPU.nNode = mesh.nNode;
    meshGPU.nEdge = mesh.nEdge;
    meshGPU.nBFace = mesh.nBFace;

    meshGPU.xy = toDevice(mesh.xy.data(), mesh.xy.size());
    meshGPU.area = toDevice(mesh.area.data(), mesh.area.size());
    meshGPU.h = toDevice(mesh.h.data(), mesh.h.size());
    meshGPU.Minv = toDevice(mesh.Minv.data(), mesh.Minv.size());
    meshGPU.edge = toDevice(mesh.edge.data(), mesh.edge.size());
    meshGPU.nu = toDevice(mesh.nu.data(), mesh.nu.size());
    meshGPU.bNode = toDevice(mesh.bNode.data(), mesh.bNode.size());
    meshGPU.bNu = toDevice(mesh.bNu.data(), mesh.bNu.size());
    meshGPU.bType = toDevice(mesh.bType.data(), mesh.bType.size());
    meshGPU.isWall = toDevice(mesh.isWall.data(), mesh.isWall.size());
    meshGPU.nodeEdgeStart = toDevice(mesh.nodeEdgeStart.data(), mesh.nodeEdgeStart.size());
    meshGPU.nodeEdge = toDevice(mesh.nodeEdge.data(), mesh.nodeEdge.size());
    meshGPU.nodeBFaceStart = toDevice(mesh.nodeBFaceStart.data(), mesh.nodeBFaceStart.size());
    meshGPU.nodeBFace = toDevice(mesh.nodeBFace.data(), mesh.nodeBFace.size());

    return meshGPU;
}

void freeMeshGPU(MeshGPU& meshGPU){
    /*
    Free the device arrays of a mesh.

    Inputs:
        meshGPU (MeshGPU): mesh returned by uploadMesh.

    Outputs:
        None.
    */
    CHECK_CUDA(cudaFree(meshGPU.xy));
    CHECK_CUDA(cudaFree(meshGPU.area));
    CHECK_CUDA(cudaFree(meshGPU.h));
    CHECK_CUDA(cudaFree(meshGPU.Minv));
    CHECK_CUDA(cudaFree(meshGPU.edge));
    CHECK_CUDA(cudaFree(meshGPU.nu));
    CHECK_CUDA(cudaFree(meshGPU.bNode));
    CHECK_CUDA(cudaFree(meshGPU.bNu));
    CHECK_CUDA(cudaFree(meshGPU.bType));
    CHECK_CUDA(cudaFree(meshGPU.isWall));
    CHECK_CUDA(cudaFree(meshGPU.nodeEdgeStart));
    CHECK_CUDA(cudaFree(meshGPU.nodeEdge));
    CHECK_CUDA(cudaFree(meshGPU.nodeBFaceStart));
    CHECK_CUDA(cudaFree(meshGPU.nodeBFace));
}
