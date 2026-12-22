#include "solver_gpu.h"
#include "mesh_gpu.h"
#include "cuda_check.h"
#include "gas.h"

SolverGPU::SolverGPU(const Mesh& mesh, const Params& params, const Eigen::Matrix4Xd& U0): Solver(mesh, params, U0) {
    d_mesh = uploadMesh(mesh); // copy everything from host to device

    size_t nodeBytes = 4 * mesh.nNode * sizeof(double); // memory needed for the nodes

    // allocate memories
    CHECK_CUDA(cudaMalloc(&d_U, nodeBytes));
    CHECK_CUDA(cudaMalloc(&d_Ustar, nodeBytes));
    CHECK_CUDA(cudaMalloc(&d_V, nodeBytes));
    CHECK_CUDA(cudaMalloc(&d_gx, nodeBytes));
    CHECK_CUDA(cudaMalloc(&d_gy, nodeBytes));
    CHECK_CUDA(cudaMalloc(&d_phi, nodeBytes));
    CHECK_CUDA(cudaMalloc(&d_Vmax, nodeBytes));
    CHECK_CUDA(cudaMalloc(&d_Vmin, nodeBytes));
    CHECK_CUDA(cudaMalloc(&d_r, nodeBytes));
    CHECK_CUDA(cudaMalloc(&d_F, 4 * mesh.nEdge * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_Fb, 4 * mesh.nBFace * sizeof(double)));

    // phi = 1 when useLimiter = false
    // Initialize d_phi to be 1
    Eigen::Matrix4Xd ones = Eigen::Matrix4Xd::Ones(4, mesh.nNode);
    CHECK_CUDA(cudaMemcpy(d_phi, ones.data(), nodeBytes, cudaMemcpyHostToDevice)); 

    // copy U from host to device
    uploadU();
}

SolverGPU::~SolverGPU(){
    freeMeshGPU(d_mesh);
    CHECK_CUDA(cudaFree(d_U));
    CHECK_CUDA(cudaFree(d_Ustar));
    CHECK_CUDA(cudaFree(d_V));
    CHECK_CUDA(cudaFree(d_gx));
    CHECK_CUDA(cudaFree(d_gy));
    CHECK_CUDA(cudaFree(d_phi));
    CHECK_CUDA(cudaFree(d_Vmax));
    CHECK_CUDA(cudaFree(d_Vmin));
    CHECK_CUDA(cudaFree(d_r));
    CHECK_CUDA(cudaFree(d_F));
    CHECK_CUDA(cudaFree(d_Fb));
}

void SolverGPU::uploadU(){
    CHECK_CUDA(cudaMemcpy(d_U, U.data(), 4 * mesh.nNode * sizeof(double), cudaMemcpyHostToDevice));
}

void SolverGPU::downloadU() {
    CHECK_CUDA(cudaMemcpy(U.data(), d_U, 4 * mesh.nNode * sizeof(double), cudaMemcpyDeviceToHost));
}

__global__ void primitivesKernel(int nNode, const double* U, double* V){
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i < nNode){
        // point each thread to the start of the node
        // startV = V + 4*i;
        // startU = U + 4*i;
        Eigen::Map<Eigen::Vector4d>(V + 4*i) = cons2prim(Eigen::Map<const Eigen::Vector4d>(U + 4*i));
    }
}

void SolverGPU::primitivesGPU(const double* U, double* V) const {
    primitivesKernel<<<(mesh.nNode + 255) / 256, 256>>>(mesh.nNode, U, V);
    CHECK_CUDA(cudaGetLastError());
}

__global__ void gradientKernel(MeshGPU d_mesh, bool weightedLsq, const double* V, double* gx, double* gy){
    int n = blockIdx.x * blockDim.x + threadIdx.x; // one thread per node

    if(n < d_mesh.nNode){
        Eigen::Vector4d bx = Eigen::Vector4d::Zero();
        Eigen::Vector4d by = Eigen::Vector4d::Zero();

        for(int k=d_mesh.nodeEdgeStart[n]; k<d_mesh.nodeEdgeStart[n+1]; k++){
            int e = d_mesh.nodeEdge[k];
            int i = d_mesh.edge[2*e];
            int j = d_mesh.edge[2*e+1];

            Eigen::Vector2d dx = Eigen::Map<const Eigen::Vector2d>(d_mesh.xy + 2*j) - Eigen::Map<const Eigen::Vector2d>(d_mesh.xy + 2*i);
            Eigen::Vector4d dV = Eigen::Map<const Eigen::Vector4d>(V + 4*j) - Eigen::Map<const Eigen::Vector4d>(V + 4*i);

            if(weightedLsq){
                double dx_norm = dx.norm();
                double w2 = 1.0 / (dx_norm * dx_norm * dx_norm * dx_norm);
                dV *= w2;
            }

            bx += dV * dx.x();
            by += dV * dx.y();
        }
        Eigen::Map<const Eigen::Matrix2d> Minv_n(d_mesh.Minv + 4*n); // get the current Minv at node n

        Eigen::Map<Eigen::Vector4d>(gx + 4*n) = Minv_n(0,0) * bx + Minv_n(0,1) * by;
        Eigen::Map<Eigen::Vector4d>(gy + 4*n) = Minv_n(1,0) * bx + Minv_n(1,1) * by;
    }
}

void SolverGPU::lsqGradientsGPU(const double* V, double* gx, double* gy) const {
    gradientKernel<<<(mesh.nNode + 255) / 256, 256>>>(d_mesh, params.weightedLsq, V, gx, gy);
    CHECK_CUDA(cudaGetLastError());
}