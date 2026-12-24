import numpy as np
from matplotlib import pyplot as plt

nx = np.array([240, 480, 960, 1920])
ny = np.array([90, 180, 360, 720])

N = (nx+1)*(ny+1)

cpu_time = np.array([8.24, 35.0, 151.9, 600.7])
gpu_time = np.array([0.792, 2.82, 10.4, 40.7])

plt.figure(figsize=(6, 4))
plt.plot(N, cpu_time, marker='o', label='CPU')
plt.plot(N, gpu_time, marker='o', label='GPU')
plt.xscale('log')
plt.yscale('log')
plt.xlabel(r'$N$ (number of nodes)')
plt.ylabel(r'Time (seconds)')
plt.suptitle(r'Ramp Case Performance Comparison')
plt.title(r'Runs 2000 steps at constant CFL number across $N$', fontsize=10)
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig('performance_comparison.png', dpi=450, bbox_inches='tight')