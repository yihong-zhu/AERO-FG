# ========== shockTube ==========
g++ -O3 -fopenmp -Wall -Wextra -Iinclude cases/shockTube.cpp src/mesh.cpp src/solver.cpp -o cases/shockTube
echo "Compiled cases/shockTube.cpp"

# ========== ramp ==========
g++ -O3 -fopenmp -Wall -Wextra -Iinclude cases/ramp.cpp src/mesh.cpp src/solver.cpp -o cases/ramp
echo "Compiled cases/ramp.cpp"

# ========== isentropic Vortex ==========
g++ -O3 -fopenmp -Wall -Wextra -Iinclude cases/isentropicVortex.cpp src/mesh.cpp src/solver.cpp -o cases/isentropicVortex
echo "Compiled cases/isentropicVortex.cpp"

# ========== flat plate ==========
g++ -O3 -fopenmp -Wall -Wextra -Iinclude cases/flatPlate.cpp src/mesh.cpp src/solver.cpp -o cases/flatPlate
echo "Compiled cases/flatPlate.cpp"
