"""
Shock-angle check of the supersonic ramp (cases/ramp.cpp): Mach 2 flow over an 8 deg ramp starting at
x = 0.5 in the channel [0, 4] x [0, 1.5]. The measured angle of the incident oblique shock is compared
with the weak-branch solution of the theta-beta-M relation.

The shock is located by the p = (p1 + p2)/2 crossings along horizontal lines y = const in the last
snapshot, and beta comes from a straight-line fit through them.

Figure checkRamp.pdf: p/p_inf field with the exact incident shock (dashed) and the measured
crossings (markers).

Run after cases/ramp (or cases/ramp_gpu) has written ramp_mesh.bin and ramp.sol.
Usage, from checks/: python checkRamp.py [cpu|gpu]   (reads ../output/ramp/<cpu|gpu>/, default cpu)
"""
import glob

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.optimize import brentq
from helper import read_mesh, read_solution, run_dir, figure_name

from plotStyle import _OKABE_ITO, _set_publication_style
_set_publication_style()

output_dir = run_dir('ramp')
gamma = 1.4

# free stream and geometry of cases/ramp.cpp and rampMesh
mach_inf = 2.0
p_inf = 1e5
ramp_start = 0.5
theta = np.deg2rad(8.0)
height = 1.5


def theta_of_beta(beta, mach):
    """
    Flow deflection angle behind an oblique shock (theta-beta-M relation).

    Inputs:
        beta (float): shock angle [rad].
        mach (float): upstream Mach number.

    Outputs:
        float: deflection angle theta [rad].
    """
    numerator = 2.0 / np.tan(beta) * (mach**2 * np.sin(beta)**2 - 1.0)
    denominator = mach**2 * (gamma + np.cos(2.0 * beta)) + 2.0
    return np.arctan(numerator / denominator)


# ---------- exact shock angle ----------
# weak branch: theta(beta) increases from 0 at the Mach angle to theta_max, so bracket below the beta of theta_max
mach_angle = np.arcsin(1.0 / mach_inf)
betas = np.linspace(mach_angle + 1e-6, np.pi / 2 - 1e-6, 20001)
beta_max = betas[np.argmax(theta_of_beta(betas, mach_inf))]
beta = brentq(lambda b: theta_of_beta(b, mach_inf) - theta, mach_angle + 1e-6, beta_max)

# normal-shock pressure ratio, only used for the mid-shock pressure level
mn1 = mach_inf * np.sin(beta)
p_ratio = 1.0 + 2.0 * gamma / (gamma + 1.0) * (mn1**2 - 1.0)
x_reflect = ramp_start + height / np.tan(beta)

# ---------- measured shock angle ----------
xy, tri = read_mesh(output_dir + 'ramp_mesh.bin')
snapshot_files = output_dir + 'ramp.sol'
t, V = read_solution(snapshot_files)
p = V[:, 3]

# for y <= 1.2 the first crossing from the left is the incident shock: the reflected shock starts at
# x_reflect ~ 2.5 and runs downstream
triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)
p_interp = mtri.LinearTriInterpolator(triangulation, p)
p_mid = 0.5 * (1.0 + p_ratio) * p_inf
y_levels = np.linspace(0.3, 1.2, 10)
x_line = np.linspace(ramp_start, x_reflect, 4001)
x_cross = np.zeros(len(y_levels))
for k in range(len(y_levels)):
    p_line = p_interp(x_line, np.full(len(x_line), y_levels[k]))
    i = np.argmax(p_line > p_mid)
    # linear interpolation between the two samples around the crossing
    x_cross[k] = x_line[i - 1] + (p_mid - p_line[i - 1]) / (p_line[i] - p_line[i - 1]) * (x_line[i] - x_line[i - 1])
slope, x_intercept = np.polyfit(y_levels, x_cross, 1)   # x = x_intercept + y / tan(beta)
beta_measured = np.arctan(1.0 / slope)

print(f't = {t:.5f}')
print(f'shock angle: measured {np.rad2deg(beta_measured):.3f} deg, exact {np.rad2deg(beta):.3f} deg, '
      f'error {np.rad2deg(beta_measured - beta):+.3f} deg')

# ---------- figure ----------
fig, ax = plt.subplots(figsize=(5.0, 2.4))
image = ax.tripcolor(triangulation, p / p_inf, shading='gouraud', cmap='plasma')
# colorbar axes with the same height as the equal-aspect plot
colorbar = fig.colorbar(image,cax=make_axes_locatable(ax).append_axes('right', size='3%', pad=0.08))
colorbar.set_label(r'Pressure $p/p_\infty$')
ax.plot([ramp_start, x_reflect], [0.0, height], 'k--', lw=1.0, label=r'Exact Incident Shock')
ax.plot(x_cross, y_levels, 'o', markersize=4, markerfacecolor='none',
        markeredgewidth=1.0, markeredgecolor=_OKABE_ITO[1], label=r'Measured $p = (p_1 + p_2)/2$')
ax.fill_between([ramp_start, 4.0], 0.0, [0.0, (4.0 - ramp_start) * np.tan(theta)],
                color='0.85', lw=0)   # shade the solid under the ramp
ax.set_xlim(0.0, 4.0)
ax.set_ylim(0.0, height)
ax.set_aspect('equal')
ax.set_xlabel(r'$x$')
ax.set_ylabel(r'$y$')
# legend above the axes: inside, it would cover the shock it labels
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8, borderaxespad=0.2)
# fig.savefig('checkRamp.pdf')
fig.savefig(figure_name('ramp.png'), dpi=600)
