"""
Steady velocity field u/U_inf of the laminar flat plate (cases/flatPlate.cpp: M = 0.3, Re_L = 1e5, 126 x 69 nodes
on [-0.25, 1] x [0, 0.5], plate from x = 0 to 1), last snapshot t = 15 (u changes by < 2e-8 between the last two
snapshots). The y axis is stretched ~25x: at true aspect the boundary layer (delta_99 = 0.016 at x = 1) is invisible.
White line: simulated u/U = 0.99 contour; dashed line: Blasius 99% thickness delta_99 = 4.91 x / sqrt(Re_x).

Figure plotFlatPlateField.pdf and .png (website).

Run after cases/flatPlate (or _gpu) has written flatPlate_mesh.bin and flatPlate_NNNN.sol.
Usage, from checks/: python plotFlatPlateField.py [cpu|gpu]   (reads ../output/flatPlate/<cpu|gpu>/, default cpu)
"""
import glob

import numpy as np
import matplotlib.tri as mtri
from matplotlib import pyplot as plt

from helper import read_mesh, read_solution, run_dir, figure_name
from plotStyle import _set_publication_style
_set_publication_style()

u_inf = 0.3
Re = 1e5   # based on the plate length L = 1

xy, tri = read_mesh(run_dir('flatPlate') + 'flatPlate_mesh.bin')
t, V = read_solution(sorted(glob.glob(run_dir('flatPlate') + 'flatPlate_[0-9][0-9][0-9][0-9].sol'))[-1])
triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)

fig, ax = plt.subplots(figsize=(6.0, 2.2), layout='constrained')
image = ax.tripcolor(triangulation, V[:, 1] / u_inf, shading='gouraud', cmap='bwr', vmin=0.0, vmax=1.05)
colorbar = fig.colorbar(image, ax=ax, pad=0.02, aspect=12)
colorbar.set_ticks([0.0, 0.5, 1.0])
colorbar.set_label(r'Velocity $u/U_\infty$')

# the colormap saturates above u/U ~ 0.9, so draw the simulated u/U = 0.99 contour to compare with delta_99;
# only for x > 0.1: near the leading edge the flow dips below 0.99 well above the plate and Blasius does not apply
downstream = mtri.Triangulation(xy[:, 0], xy[:, 1], tri, mask=xy[tri, 0].min(axis=1) < 0.1)
contour_color = 'greenyellow'
ax.tricontour(downstream, V[:, 1] / u_inf, levels=[0.99], colors=contour_color, linewidths=1.2)
# tricontour makes no legend entry, so an empty line carries the label
ax.plot([], [], '-', color=contour_color, lw=1.2, label=r'Simulation $u/U_\infty = 0.99$')
x_plate = np.linspace(1e-4, 1.0, 400)
ax.plot(x_plate, 4.91 * x_plate / np.sqrt(Re * x_plate), 'k--', lw=1.0, label=r'Blasius $\delta_{99}$')
ax.plot([0.0, 1.0], [0.0, 0.0], 'k-', lw=3.0, solid_capstyle='butt', clip_on=False, label='Plate')

ax.set_xlim(-0.25, 1.0)
ax.set_ylim(0.0, 0.04)
ax.set_xlabel(r'$x/L$')
ax.set_ylabel(r'$y/L$')
ax.legend(loc='upper left')

# fig.savefig('plotFlatPlateField.pdf')
fig.savefig(figure_name('FlatPlateField.png'), dpi=450)
