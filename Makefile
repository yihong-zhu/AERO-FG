# make: builds every case for the CPU (cases/<name>) and the GPU (cases/<name>_gpu, output in output/<case>/gpu/).
# Unit tests have their own Makefile: make -C tests. Add -j to compile in parallel.
# Load modules first: ml devel gcc/12.4.0 eigen/3.4.0 cuda/12.4.0.
# GPU_ARCH = sm_80 runs on A100/A30/A40/L40S/H100; older cards need e.g. make GPU_ARCH=sm_70.

CXX       = g++
CXXFLAGS  = -std=c++17 -O3 -fopenmp -Wall -Wextra -Iinclude -MMD -MP
NVCC      = nvcc
GPU_ARCH  = sm_80
NVCCFLAGS = -std=c++17 -O3 -arch=$(GPU_ARCH) --expt-relaxed-constexpr -diag-suppress 20012 -Iinclude -Xcompiler -fopenmp

BUILD      = build
CASES      = cases/shockTube cases/ramp cases/isentropicVortex cases/flatPlate cases/christmasTree
GPU_CASES  = $(CASES:%=%_gpu)
SOLVER_OBJ = $(BUILD)/src/mesh.o $(BUILD)/src/solver.o
GPU_OBJ    = $(BUILD)/src/mesh_gpu.o $(BUILD)/src/solver_gpu.o
# nvcc writes no dependency files, so any header change rebuilds all GPU objects
HEADERS    = $(wildcard include/*.h)

all: $(CASES) $(GPU_CASES)

$(CASES): %: $(BUILD)/%.o $(SOLVER_OBJ)
	$(CXX) -fopenmp $^ -o $@

# GPU cases: the same case source compiled as CUDA with -DUSE_GPU (SolverType = SolverGPU)
$(GPU_CASES): %_gpu: $(BUILD)/gpu/%.o $(GPU_OBJ) $(SOLVER_OBJ)
	$(NVCC) -arch=$(GPU_ARCH) -Xcompiler -fopenmp $^ -o $@

$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/gpu/%.o: %.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -x cu -DUSE_GPU -c $< -o $@

$(BUILD)/%.o: %.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

-include $(CASES:%=$(BUILD)/%.d) $(SOLVER_OBJ:.o=.d)
