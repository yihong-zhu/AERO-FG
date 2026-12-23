#pragma once
#include "solver.h"
#include "mesh_gpu.h"

class SolverGPU : public Solver{
    public:
        MeshGPU d_mesh;
        double *d_U, *d_Ustar, *d_V, *d_gx, *d_gy, *d_phi, *d_Vmax, *d_Vmin, *d_r; // all are size 4 x nNode
        double *d_F; // size 4 x nEdge
        double *d_Fb; // size 4 x nBFace

        SolverGPU(const Mesh& mesh, const Params& params, const Eigen::Matrix4Xd& U0);
        ~SolverGPU();
        SolverGPU(const SolverGPU&) = delete;

        void uploadU(); // host U -> d_U
        void downloadU(); // d_U -> host U

        // building blocks on device pointers
        void primitivesGPU(const double* U, double* V) const;
        void lsqGradientsGPU(const double* V, double* gx, double* gy) const;
        void gradientMinMaxGPU(const double* V, double* Vmax, double* Vmin, double* gx, double* gy) const;
        void limiterGPU(const double* V, const double* gx, const double* gy, double* phi);
        void interiorFluxesGPU(const double* V, const double* gx, const double* gy, const double* phi);
        void boundaryFluxesGPU(const double* V);
        void fluxGatherGPU(const double* F, const double* Fb, double* r);
        void computeResidualGPU(const double* U, double* r);
        void timeStepping(double dt);
        void run(int saveFreq = -1, const std::string& prefix = "");
};
