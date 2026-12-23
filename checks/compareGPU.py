"""
GPU vs CPU solution files of one case: for every .sol in ../output/<case>/cpu/ that also exists in
../output/<case>/gpu/, prints the time of both files and the max difference per primitive variable
(rho, u, v, p), relative to max |rho|, the max speed (for u and v) and max |p| of the CPU solution.

The production GPU build uses FMA, so it is not bit-identical to the CPU: per-step rounding differences of
~1e-16 grow over thousands of steps. Smooth or steady runs should still agree far below the discretization
error; chaotic unsteady runs (christmasTree vortex shedding) decorrelate, so compare their statistics instead.
The GPU build without FMA (make gpu_nofma) must match a CPU run of the current code bit for bit.
Also printed: how many nodes differ above each threshold, and where the largest pressure difference is
(for single-mesh cases, whose mesh file sits next to the solutions).

Usage, from checks/:  python compareGPU.py <case>      e.g. python compareGPU.py ramp
"""
import glob
import os
import sys

import numpy as np

from helper import read_mesh, read_solution

case = sys.argv[1]
cpu_dir = f'../output/{case}/cpu/'
gpu_dir = f'../output/{case}/gpu/'

names = ['rho', 'u', 'v', 'p']
for cpu_file in sorted(glob.glob(cpu_dir + '*.sol')):
    gpu_file = gpu_dir + os.path.basename(cpu_file)
    if not os.path.exists(gpu_file):
        continue
    t_cpu, V_cpu = read_solution(cpu_file)
    t_gpu, V_gpu = read_solution(gpu_file)
    line = f'{os.path.basename(cpu_file):28s} t = {t_cpu:.6g} (gpu {t_gpu:.6g})'
    # u and v relative to the max speed: v is identically 0 in the shock tube
    speed = np.max(np.hypot(V_cpu[:, 1], V_cpu[:, 2]))
    scale = [np.max(np.abs(V_cpu[:, 0])), speed, speed, np.max(np.abs(V_cpu[:, 3]))]
    for q in range(4):
        err = np.max(np.abs(V_gpu[:, q] - V_cpu[:, q])) / scale[q]
        line += f'   {names[q]} {err:.2e}'
    print(line)

    # how localized the differences are: nodes above each relative threshold (all four variables together),
    # bit-identical nodes, and where the largest pressure difference sits
    rel = np.abs(V_gpu - V_cpu) / np.array(scale)
    rel_node = np.max(rel, axis=1)
    counts = '   '.join(f'> {tol:.0e}: {np.sum(rel_node > tol)}' for tol in [1e-12, 1e-8, 1e-4, 1e-2])
    print(f'{"":28s} nodes (of {len(rel_node)}): bit-identical {np.sum(np.all(V_gpu == V_cpu, axis=1))}   {counts}')
    mesh_file = sorted(glob.glob(cpu_dir + '*mesh.bin'))
    if len(mesh_file) > 0:
        xy, tri = read_mesh(mesh_file[0])
        if len(xy) == len(rel_node):
            k = np.argmax(rel[:, 3])
            print(f'{"":28s} largest p difference at (x, y) = ({xy[k, 0]:.4g}, {xy[k, 1]:.4g})')
