# Incremental build of the cases and unit tests. Load the compiler and Eigen modules first
# (e.g. ml devel gcc/12.4.0 eigen/3.4.0).
#   make            all cases (cases/shockTube, ...)
#   make tests      all unit tests (tests/test_mesh, ...)
#   make check      build and run all unit tests
#   make gputests   GPU unit tests (also load cuda/12.4.0; GPU_ARCH=sm_80 by default, e.g. make gputests GPU_ARCH=sm_70)
#   make clean      remove build/ and the executables
# Add -j to compile in parallel. Header dependencies are tracked (-MMD), so editing a header
# rebuilds exactly the objects that include it.

CXX      = g++
CXXFLAGS = -std=c++17 -O3 -fopenmp -Wall -Wextra -Iinclude -MMD -MP
LDFLAGS  = -fopenmp

BUILD = build
CASES = cases/shockTube cases/ramp cases/isentropicVortex cases/flatPlate cases/christmasTree
TESTS = tests/test_mesh tests/test_roe tests/test_viscous tests/test_gradient tests/test_limiter tests/test_solver tests/test_farfield
SOLVER_OBJ = $(BUILD)/src/mesh.o $(BUILD)/src/solver.o
# GPU: sm_80 SASS + PTX runs on A100/A30/A40/L40S/H100; older cards (V100 sm_70, ...) need GPU_ARCH set
NVCC      = nvcc
GPU_ARCH  = sm_80
NVCCFLAGS = -std=c++17 -O3 -arch=$(GPU_ARCH) --expt-relaxed-constexpr -diag-suppress 20012 -Iinclude
GPU_TESTS = tests/test_gpu_physics tests/test_gpu_physics_nofma tests/test_gpu_solver tests/test_gpu_solver_nofma
GPU_OBJ       = $(BUILD)/src/mesh_gpu.o $(BUILD)/src/solver_gpu.o
GPU_OBJ_NOFMA = $(BUILD)/nofma/src/mesh_gpu.o $(BUILD)/nofma/src/solver_gpu.o
# GPU objects are few, so any header change rebuilds all of them (no nvcc dependency files)
GPU_HEADERS   = $(wildcard include/*.h tests/*.h)

all: $(CASES)
tests: $(TESTS)
gputests: $(GPU_TESTS)

check: tests
	for t in $(TESTS); do ./$$t || exit 1; done

# each executable: its own object plus the solver objects
$(CASES) $(TESTS): %: $(BUILD)/%.o $(SOLVER_OBJ)
	$(CXX) $(LDFLAGS) $^ -o $@

$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# same source twice: FMA on (production) and --fmad=false (bit-for-bit against the host)
tests/test_gpu_physics: tests/test_gpu_physics.cu $(wildcard include/*.h)
	$(NVCC) $(NVCCFLAGS) $< -o $@

tests/test_gpu_physics_nofma: tests/test_gpu_physics.cu $(wildcard include/*.h)
	$(NVCC) $(NVCCFLAGS) --fmad=false -DBITWISE $< -o $@

# GPU executables: nvcc links the .cu objects with the g++-built solver objects (which need OpenMP).
# The _nofma variant uses kernels compiled with --fmad=false, for bit-for-bit comparison with the CPU.
tests/test_gpu_solver: $(BUILD)/tests/test_gpu_solver.o $(GPU_OBJ) $(SOLVER_OBJ)
	$(NVCC) -arch=$(GPU_ARCH) -Xcompiler -fopenmp $^ -o $@

tests/test_gpu_solver_nofma: $(BUILD)/nofma/tests/test_gpu_solver.o $(GPU_OBJ_NOFMA) $(SOLVER_OBJ)
	$(NVCC) -arch=$(GPU_ARCH) -Xcompiler -fopenmp $^ -o $@

$(BUILD)/%.o: %.cu $(GPU_HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/nofma/%.o: %.cu $(GPU_HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) --fmad=false -DBITWISE -c $< -o $@

clean:
	rm -rf $(BUILD) $(CASES) $(TESTS) $(GPU_TESTS)

OBJS = $(patsubst %,$(BUILD)/%.o,$(CASES) $(TESTS)) $(SOLVER_OBJ)
-include $(OBJS:.o=.d)

.PHONY: all tests gputests check clean
