# Incremental build of the cases and unit tests. Load the compiler and Eigen modules first
# (e.g. ml devel gcc/12.4.0 eigen/3.4.0).
#   make            all cases (cases/shockTube, ...)
#   make tests      all unit tests (tests/test_mesh, ...)
#   make check      build and run all unit tests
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
# old verified code, the reference for test_roe
GAS_OLD = $(HOME)/codes/compressibleEulerFVM/Gas.cpp

all: $(CASES)
tests: $(TESTS)

check: tests
	for t in $(TESTS); do ./$$t || exit 1; done

# each executable: its own object plus the solver objects
$(CASES) $(TESTS): %: $(BUILD)/%.o $(SOLVER_OBJ)
	$(CXX) $(LDFLAGS) $^ -o $@

tests/test_roe: $(BUILD)/gas_old.o

$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/gas_old.o: $(GAS_OLD)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD) $(CASES) $(TESTS)

OBJS = $(patsubst %,$(BUILD)/%.o,$(CASES) $(TESTS)) $(SOLVER_OBJ) $(BUILD)/gas_old.o
-include $(OBJS:.o=.d)

.PHONY: all tests check clean
