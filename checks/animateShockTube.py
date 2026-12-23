"""
Animation of the shock tube (cases/shockTube.cpp, nx = 301, ny = 31 on [-10, 10] x [-1, 1]) for the website:
2D pressure (top) and density (bottom) fields from t = 0 to 0.04 s, true aspect ratio; density shows the contact.
Sod problem in a closed tube (slip walls on all four sides): left state (1 kg/m^3, 0 m/s, 1e5 Pa), right state
(0.125 kg/m^3, 0 m/s, 1e4 Pa). The shock reflects off the right wall at 18.05 ms, the fan head reaches the left
wall at 26.7 ms, the reflected shock hits the contact at 25.7 ms (re-shock: transmitted shock to the left,
second shock back to the wall, which reflects again at 30.8 ms). beta-MUSCL with the Venkatakrishnan limiter, Roe flux with the Harten-Hyman entropy fix,
dt = 1e-5 s, snapshot every 10 steps.

Output: shockTube.mp4 (H.264, for the website).

Run from checks/ (python animateShockTube.py [cpu|gpu], default cpu) after cases/shockTube has written
../output/shockTube/<cpu|gpu>/shockTube_nx301_mesh.bin and _NNNN.sol,
with ffmpeg on the path: ml system ffmpeg/5.0 (ffmpeg/7.1 on Sherlock has no H.264 encoder).
"""
import glob

import matplotlib.tri as mtri
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from mpl_toolkits.axes_grid1 import make_axes_locatable

from helper import read_mesh, read_solution, run_dir, figure_name
from plotStyle import _set_publication_style
_set_publication_style()

nx = 301
xy, tri = read_mesh(run_dir('shockTube') + f'shockTube_nx{nx}_mesh.bin')
# every 4th snapshot: 0.4 ms per frame
files = sorted(glob.glob(run_dir('shockTube') + f'shockTube_nx{nx}_[0-9][0-9][0-9][0-9].sol'))[::4]
triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)

fig, axes = plt.subplots(2, 1, figsize=(7.0, 2.2), sharex=True)
# explicit margins: animation writers ignore savefig.bbox = 'tight'; right margin leaves room for the colorbar labels
fig.subplots_adjust(left=0.07, right=0.88, bottom=0.19, top=0.89, hspace=0.05)
t, V = read_solution(files[0])
# pressure on top, density below (density shows the contact); colour limits fixed over the whole run:
# p in [10, 105] kPa, rho in [0.125, 1.0] kg/m^3
columns = [3, 0]   # p, rho in V
scales = [1e-3, 1.0]   # Pa -> kPa
limits = [(10.0, 110.0), (0.125, 1.0)]
ticks = [[10, 60, 110], [0.2, 0.6, 1.0]]
labels = [r'$p$ [kPa]', r'$\rho$ [kg/m$^3$]']
images = []
for k in range(2):
    ax = axes[k]
    images.append(ax.tripcolor(triangulation, V[:, columns[k]] * scales[k], shading='gouraud', cmap='bwr',
                               vmin=limits[k][0], vmax=limits[k][1]))
    colorbar = fig.colorbar(images[k], cax=make_axes_locatable(ax).append_axes('right', size='1.5%', pad=0.08))
    colorbar.set_ticks(ticks[k])
    colorbar.set_label(labels[k])
    ax.set_xlim(-10, 10)
    ax.set_ylim(-1, 1)
    ax.set_aspect('equal')
    ax.set_ylabel(r'$y$ [m]')
axes[-1].set_xlabel(r'$x$ [m]')
title = axes[0].set_title('')


def update(i):
    """
    Draw snapshot i.

    Inputs:
        i (int): snapshot index into files.

    Outputs:
        list: the updated artists.
    """
    t, V = read_solution(files[i])
    for k in range(2):
        images[k].set_array(V[:, columns[k]] * scales[k])
    title.set_text(f'Sod Shock Tube, $t = {t * 1e3:.2f}$ ms')
    return images + [title]


# hold the final frame for ~2 s before the loop restarts
fps = 20
frames = list(range(len(files))) + [len(files) - 1] * 2 * fps
animation = FuncAnimation(fig, update, frames=frames, blit=False)
# yuv420p is the pixel format browsers expect and needs even pixel dimensions (7.0 x 2.2 in at dpi 300 = 2100 x 660);
# faststart puts the index at the front so playback starts before the download finishes
writer = FFMpegWriter(fps=fps, codec='libx264',
                      extra_args=['-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart'])
animation.save(figure_name('shockTube.mp4'), writer=writer, dpi=450)
