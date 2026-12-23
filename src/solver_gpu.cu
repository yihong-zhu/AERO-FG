#include "solver_gpu.h"
#include "mesh_gpu.h"
#include "cuda_check.h"
#include "gas.h"
#include "limiter.h"
#include "roe.h"
#include "viscous.h"
#include "farfield.h"

#include <iomanip>
#include <sstream>
#include <algorithm>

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

__global__ void gradientMinMaxKernel(MeshGPU d_mesh, bool weightedLsq, const double* V, double* Vmax, double* Vmin, double* gx, double* gy){
    /*
    Fused kernel of gradientKernel + limiterMinMaxKernel
    limiterMinMaxKernel computes the max and min between each node and its neighbors
    */

    int n = blockIdx.x * blockDim.x + threadIdx.x; // one thread per node

    if(n < d_mesh.nNode){
        Eigen::Vector4d bx = Eigen::Vector4d::Zero();
        Eigen::Vector4d by = Eigen::Vector4d::Zero();

        // 1 trip to global memory, store local copies
        const Eigen::Vector4d V_n = Eigen::Map<const Eigen::Vector4d>(V + 4*n);
        const Eigen::Vector2d xy_n = Eigen::Map<const Eigen::Vector2d>(d_mesh.xy + 2*n);
        Eigen::Vector4d Vmax_n = V_n;
        Eigen::Vector4d Vmin_n = V_n;

        for(int k=d_mesh.nodeEdgeStart[n]; k<d_mesh.nodeEdgeStart[n+1]; k++){
            int e = d_mesh.nodeEdge[k];
            int m; // the other end of edge e
            int i = d_mesh.edge[2*e];
            int j = d_mesh.edge[2*e+1];

            if (i == n) {
                m = j;
            } else {
                m = i;
            }

            const Eigen::Vector4d V_m = Eigen::Map<const Eigen::Vector4d>(V + 4*m);
            const Eigen::Vector2d xy_m = Eigen::Map<const Eigen::Vector2d>(d_mesh.xy + 2*m);

            Eigen::Vector2d dx = xy_m - xy_n;
            Eigen::Vector4d dV = V_m - V_n;

            if(weightedLsq){
                double dx_norm = dx.norm();
                double w2 = 1.0 / (dx_norm * dx_norm * dx_norm * dx_norm);
                dV *= w2;
            }

            bx += dV * dx.x();
            by += dV * dx.y();

            Vmax_n = Vmax_n.cwiseMax(V_m);
            Vmin_n = Vmin_n.cwiseMin(V_m);
        }
        Eigen::Map<const Eigen::Matrix2d> Minv_n(d_mesh.Minv + 4*n); // get the current Minv at node n

        Eigen::Map<Eigen::Vector4d>(gx + 4*n) = Minv_n(0,0) * bx + Minv_n(0,1) * by;
        Eigen::Map<Eigen::Vector4d>(gy + 4*n) = Minv_n(1,0) * bx + Minv_n(1,1) * by;

        // 1 final trip back to global memory
        Eigen::Map<Eigen::Vector4d>(Vmax + 4*n) = Vmax_n;
        Eigen::Map<Eigen::Vector4d>(Vmin + 4*n) = Vmin_n;
    }
}

void SolverGPU::gradientMinMaxGPU(const double* V, double* Vmax, double* Vmin, double* gx, double* gy) const {
    gradientMinMaxKernel<<<(d_mesh.nNode+255)/256,256>>>(d_mesh, params.weightedLsq, V, Vmax, Vmin, gx, gy);
    CHECK_CUDA(cudaGetLastError());
}

__global__ void limiterPhiKernel(MeshGPU d_mesh, Params params, const double* V, const double* gx, const double* gy, const double* Vmax, const double* Vmin, double* phi){
    int n = blockIdx.x * blockDim.x + threadIdx.x; // each thread maps to a node 

    if(n < d_mesh.nNode){
        double eps2 = params.K * d_mesh.h[n] * params.K * d_mesh.h[n] * params.K * d_mesh.h[n]; // (Kh_n)^3
        Eigen::Vector4d phi_n = Eigen::Vector4d::Ones();

        // make local copies of quantities for each node (1 trip to global memory)
        // These only depend on node n
        const Eigen::Vector4d gx_n = Eigen::Map<const Eigen::Vector4d>(gx + 4*n);
        const Eigen::Vector4d gy_n = Eigen::Map<const Eigen::Vector4d>(gy + 4*n);
        const Eigen::Vector4d Vmax_n = Eigen::Map<const Eigen::Vector4d>(Vmax + 4*n);
        const Eigen::Vector4d Vmin_n = Eigen::Map<const Eigen::Vector4d>(Vmin + 4*n);

        for(int k = d_mesh.nodeEdgeStart[n]; k < d_mesh.nodeEdgeStart[n+1]; k++){
            int e = d_mesh.nodeEdge[k];
            int m; // the other end of edge e
            if (d_mesh.edge[2*e] == n) {
                m = d_mesh.edge[2*e+1];
            } else {
                m = d_mesh.edge[2*e];
            }

            // make local copies of quantities for each node (1 trip to global memory)
            // These depend on both nodes n and m, so need to be inside the k loop
            const Eigen::Vector2d xy_n = Eigen::Map<const Eigen::Vector2d>(d_mesh.xy + 2*n);
            const Eigen::Vector2d xy_m = Eigen::Map<const Eigen::Vector2d>(d_mesh.xy + 2*m);
            const Eigen::Vector4d V_n = Eigen::Map<const Eigen::Vector4d>(V + 4*n);
            const Eigen::Vector4d V_m = Eigen::Map<const Eigen::Vector4d>(V + 4*m);

            Eigen::Vector2d dx = xy_m - xy_n;
            Eigen::Vector4d dV = V_m - V_n;
            Eigen::Vector4d d2 = (0.5 - params.beta) * dV + params.beta * (gx_n * dx.x() + gy_n * dx.y());

            for(int q=0; q<4; q++){
                if (d2(q) != 0) {
                    double d1;
                    double V_nq = V_n(q);
                    if (d2(q) > 0) {
                        // d1 = Vmax(q, n) - V(q, n);
                        d1 = Vmax_n(q) - V_nq;
                    } else {
                        // d1 = Vmin(q, n) - V(q, n);
                        d1 = Vmin_n(q) - V_nq;
                    }
                    phi_n(q) = std::min(phi_n(q), venkata(d1, d2(q), eps2));
                }
            }
        }

        // 1 final trip back to global memory
        Eigen::Map<Eigen::Vector4d>(phi + 4*n) = phi_n;
    }
}

void SolverGPU::limiterGPU(const double* V, const double* gx, const double* gy, double* phi) {
    int nBlocks = (mesh.nNode + 255) / 256;
    limiterPhiKernel<<<nBlocks, 256>>>(d_mesh, params, V, gx, gy, d_Vmax, d_Vmin, phi);
    CHECK_CUDA(cudaGetLastError());
}

__global__ void edgeFluxKernel(MeshGPU d_mesh, Params params, const double* V, const double* gx, const double* gy, const double* phi, double* F){
    int e = blockIdx.x * blockDim.x + threadIdx.x; // one thread per edge

    if(e < d_mesh.nEdge){
        int i = d_mesh.edge[2*e];
        int j = d_mesh.edge[2*e + 1];

        Eigen::Vector2d dx = Eigen::Map<const Eigen::Vector2d>(d_mesh.xy + 2*j) - Eigen::Map<const Eigen::Vector2d>(d_mesh.xy + 2*i);
        Eigen::Vector2d nu = Eigen::Map<const Eigen::Vector2d>(d_mesh.nu + 2*e);
        double len = nu.norm();
        Eigen::Vector2d n = nu / len;
        Eigen::Vector4d dV = Eigen::Map<const Eigen::Vector4d>(V + 4*j) - Eigen::Map<const Eigen::Vector4d>(V + 4*i);

        Eigen::Vector4d VL, VR; 
        Eigen::Map<const Eigen::Vector4d> V_i(V + 4*i);
        Eigen::Map<const Eigen::Vector4d> V_j(V + 4*j);
        Eigen::Map<const Eigen::Vector4d> phi_i(phi + 4*i);
        Eigen::Map<const Eigen::Vector4d> phi_j(phi + 4*j);
        Eigen::Map<const Eigen::Vector4d> gx_i(gx + 4*i);
        Eigen::Map<const Eigen::Vector4d> gx_j(gx + 4*j);
        Eigen::Map<const Eigen::Vector4d> gy_i(gy + 4*i);
        Eigen::Map<const Eigen::Vector4d> gy_j(gy + 4*j); 

        if(params.secondOrder){ 
            // linear reconstruction with venkata limiter, second order scheme  
            VL = V_i + (0.5 - params.beta) * dV + params.beta * phi_i.cwiseProduct(gx_i*dx.x() + gy_i*dx.y());
            VR = V_j - (0.5 - params.beta) * dV - params.beta * phi_j.cwiseProduct(gx_j*dx.x() + gy_j*dx.y());
        }else{ 
            // constant reconstruction, first-order scheme
            VL = V_i;
            VR = V_j;
        }

        // convective flux
        Eigen::Vector4d Fc = roeFlux(VL, VR, n, params.entropyFix) * len;

        // viscous fluxes
        Eigen::Vector4d Fv = Eigen::Vector4d::Zero();
        if(params.mu > 0){
            // nodal gradients, rows of gx/gy: 0 rho, 1 u, 2 v, 3 p
            Eigen::Vector2d gradRhoI(gx_i(0), gy_i(0)), gradRhoJ(gx_j(0), gy_j(0));
            Eigen::Vector2d gradUI(gx_i(1), gy_i(1)),   gradUJ(gx_j(1), gy_j(1));
            Eigen::Vector2d gradVI(gx_i(2), gy_i(2)),   gradVJ(gx_j(2), gy_j(2));
            Eigen::Vector2d gradPI(gx_i(3), gy_i(3)),   gradPJ(gx_j(3), gy_j(3));

            // compute temperature gradients at nodes i and j
            double TI = temperature(V_i);
            double TJ = temperature(V_j);
            Eigen::Vector2d gradTI = temperatureGradient(V_i, gradRhoI, gradPI);
            Eigen::Vector2d gradTJ = temperatureGradient(V_j, gradRhoJ, gradPJ);

            // edge-corrected gradients at the edge midpoint
            Eigen::Vector2d gradu = faceGradient(gradUI, gradUJ, V_i(1), V_j(1), dx);
            Eigen::Vector2d gradv = faceGradient(gradVI, gradVJ, V_i(2), V_j(2), dx);
            Eigen::Vector2d gradT = faceGradient(gradTI, gradTJ, TI, TJ, dx);

            double uAvg = 0.5 * (V_i(1) + V_j(1));
            double vAvg = 0.5 * (V_i(2) + V_j(2));
            Fv = viscousFlux(uAvg, vAvg, gradu, gradv, gradT, nu, params.mu); // use nu, need full length
        }

        Eigen::Map<Eigen::Vector4d>(F + 4*e) = Fc - Fv;
    }
}

__global__ void fluxGatherKernel(MeshGPU d_mesh, const double* F, const double* Fb, double* r){
    int n = blockIdx.x * blockDim.x + threadIdx.x; // one thread per node

    if(n < d_mesh.nNode){
        Eigen::Vector4d r_n = Eigen::Vector4d::Zero();
        for(int k = d_mesh.nodeEdgeStart[n]; k < d_mesh.nodeEdgeStart[n+1]; k++){
            int e = d_mesh.nodeEdge[k];
            if(d_mesh.edge[2*e] == n){
                r_n += Eigen::Map<const Eigen::Vector4d>(F + 4*e); // flux leaves node n
            }else{
                r_n -= Eigen::Map<const Eigen::Vector4d>(F + 4*e); // flux enters node n
            }
        }

        for(int k = d_mesh.nodeBFaceStart[n]; k < d_mesh.nodeBFaceStart[n+1]; k++){
            r_n += Eigen::Map<const Eigen::Vector4d>(Fb + 4*d_mesh.nodeBFace[k]);
        }

        Eigen::Map<Eigen::Vector4d>(r + 4*n) = r_n;
    }
}

void SolverGPU::fluxGatherGPU(const double* F, const double* Fb, double* r){
    fluxGatherKernel<<<(mesh.nNode + 255) / 256, 256>>>(d_mesh, F, Fb, r);
    CHECK_CUDA(cudaGetLastError());
}

void SolverGPU::interiorFluxesGPU(const double* V, const double* gx, const double* gy, const double* phi) {
    edgeFluxKernel<<<(mesh.nEdge + 255) / 256, 256>>>(d_mesh, params, V, gx, gy, phi, d_F);
    CHECK_CUDA(cudaGetLastError());
}

__global__ void boundaryFluxKernel(MeshGPU d_mesh, const double* V, Eigen::Vector4d V_inlet, double p_outlet, double* Fb){
    int b = blockIdx.x * blockDim.x + threadIdx.x; // one thread per boundary face b
    if(b < d_mesh.nBFace){
        int i = d_mesh.bNode[b];
        Eigen::Map<const Eigen::Vector2d> nub(d_mesh.bNu + 2*b);
        double len = nub.norm();

        Eigen::Map<const Eigen::Vector4d> V_i(V + 4*i);

        if(d_mesh.bType[b] == Wall){
            Eigen::Map<Eigen::Vector4d>(Fb + 4*b) = Eigen::Vector4d(0, V_i(3) * nub.x(), V_i(3) * nub.y(), 0); // wall flux carries pressure only
        }else if(d_mesh.bType[b] == Inlet){
            Eigen::Map<Eigen::Vector4d>(Fb + 4*b) = farFieldFlux(V_i, V_inlet, nub/len) * len;
        }else if(d_mesh.bType[b] == Outlet){
            // pressure outlet: only the back pressure comes from outside (the one incoming acoustic wave);
            // rho, u, v of the exterior state are the vertex's own, so a boundary layer leaves undisturbed
            Eigen::Vector4d V_ext = V_i;
            V_ext(3) = p_outlet; // set pressure to outlet value
            Eigen::Map<Eigen::Vector4d>(Fb + 4*b) = farFieldFlux(V_i, V_ext, nub/len) * len;
        }
    }
}

void SolverGPU::boundaryFluxesGPU(const double* V){
    boundaryFluxKernel<<<(mesh.nBFace + 255) / 256, 256>>>(d_mesh, V, V_inlet, p_outlet, d_Fb);
    CHECK_CUDA(cudaGetLastError());
}

void SolverGPU::computeResidualGPU(const double* U, double* r){
    primitivesGPU(U, d_V);
    if(params.secondOrder && params.useLimiter){
        gradientMinMaxGPU(d_V, d_Vmax, d_Vmin, d_gx, d_gy);
        limiterGPU(d_V, d_gx, d_gy, d_phi);
    }else{
        lsqGradientsGPU(d_V, d_gx, d_gy);
    }
    interiorFluxesGPU(d_V, d_gx, d_gy, d_phi);
    boundaryFluxesGPU(d_V);
    fluxGatherGPU(d_F, d_Fb, r);
}

__global__ void stage1Kernel(MeshGPU d_mesh, double mu, double dt, const double* U, const double* r, double* Ustar){
    int n = blockIdx.x * blockDim.x + threadIdx.x;

    if(n < d_mesh.nNode){
        // one trip to global memory and grab U first (make a copy)
        const Eigen::Vector4d U_n = Eigen::Map<const Eigen::Vector4d>(U + 4*n);
        Eigen::Vector4d Ustar_n; // stage 1 does not need Ustar_n

        for(int q=0; q<4; q++){
            double L = -(r[4*n + q] / d_mesh.area[n]);
            // Ustar[4*n + q] = U[4*n + q] + dt * L;
            if( (q == 1 || q == 2) && mu > 0 && d_mesh.isWall[n] ){
                Ustar_n(q) = 0; // enforce no-slip
            }else{
                Ustar_n(q) = U_n(q) + dt * L;
            }
        }

        // one final trip to global memory to write back
        Eigen::Map<Eigen::Vector4d>(Ustar + 4*n) = Ustar_n;
    }
}

__global__ void stage2Kernel(MeshGPU d_mesh, double mu, double dt, const double* Ustar, const double* r, double* U){
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    
    if(n < d_mesh.nNode){
        // one trip to global memory and grab U and Ustar first (make copies)
        Eigen::Vector4d U_n = Eigen::Map<Eigen::Vector4d>(U + 4*n); // stage 2 needs U_n in its computation. 
        const Eigen::Vector4d Ustar_n = Eigen::Map<const Eigen::Vector4d>(Ustar + 4*n);

        for(int q=0; q<4; q++){
            double L = -(r[4*n + q] / d_mesh.area[n]);
            // U[4*n + q] = 0.5 * ((U[4*n + q] + Ustar[4*n + q]) + dt * L);
            if( (q == 1 || q == 2) && mu > 0 && d_mesh.isWall[n] ){
                U_n(q) = 0; // enforce no-slip
            }else{
                U_n(q) = 0.5 * (U_n(q) + Ustar_n(q) + dt * L);
            }
        }

        // one final trip to global memory to write back
        Eigen::Map<Eigen::Vector4d>(U + 4*n) = U_n;
    }
}

void SolverGPU::timeStepping(double dt){
    computeResidualGPU(d_U, d_r);
    stage1Kernel<<<(mesh.nNode + 255) / 256, 256>>>(d_mesh, params.mu, dt, d_U, d_r, d_Ustar);
    CHECK_CUDA(cudaGetLastError());

    computeResidualGPU(d_Ustar, d_r);
    stage2Kernel<<<(mesh.nNode + 255) / 256, 256>>>(d_mesh, params.mu, dt, d_Ustar, d_r, d_U);
    CHECK_CUDA(cudaGetLastError());

    t += dt; // update time
}

void SolverGPU::run(int saveFreq, const std::string& prefix){
    uploadU();
    // saveFreq > 0: snapshot every saveFreq steps, initial and final state included
    // saveFreq = 0: final solution only, written to prefix.sol
    // saveFreq = -1: nothing saved
    // files are prefix_0000.sol, prefix_0001.sol, ... numbered by snapshot (each file stores its own t)
    int snapshot = 0;
    auto save = [&]() {
        std::ostringstream name;
        name << prefix << "_" << std::setw(4) << std::setfill('0') << snapshot << ".sol";
        downloadU();
        writeSolution(name.str());
        snapshot++;
    };

    if (saveFreq > 0) {
        save();
    }

    int step = 0;
    while(t < params.T - 1e-12){
        double dt = std::min(params.dt, params.T - t); // adjust dt for the last step to land on T
        timeStepping(dt);
        step++;

        if (saveFreq > 0 && step % saveFreq == 0) {
            save();
        }
    }
    downloadU();

    if (saveFreq == 0) {
        // we have saveFreq == 0, so we only save the final solution to prefix.sol
        writeSolution(prefix + ".sol");
    }else if(saveFreq > 0 && step % saveFreq != 0){
        // save the final solution, unless the last step was already saved
        save();
    }
}