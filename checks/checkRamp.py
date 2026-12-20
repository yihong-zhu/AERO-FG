"""
Physics check of the supersonic ramp (AA214 final exam geometry): Mach 2 flow over an 8 deg ramp
starting at x = 0.5 in the channel [0, 4] x [0, 1.5]. The incident oblique shock leaves the ramp
corner and reflects off the top wall near x ~ 2.5.

Checks against the exact oblique-shock solution (weak branch of theta-beta-M):
    1. shock angle beta, from the p = (p1 + p2)/2 crossings along horizontal lines y = const,
       and the x-intercept of that line (should be the ramp corner x = 0.5);
    2. the uniform state behind the incident shock (p2/p1, rho2/rho1, M2, flow angle = theta),
       averaged over nodes well inside region 2;
    3. steady state: change in p between successive snapshots. Decaying -> slow transient, run longer;
       levelling off -> limiter chatter (try a larger K or first order).
Checks 1 and 2 use the last snapshot.

Figure checkRamp.pdf: p/p_inf contours with the exact incident shock (dashed) and the measured
crossings (markers).

Run from ref/ after cases/ramp has written
    ../output/ramp/ramp_mesh.bin   Mesh::writeMesh  (int32 nNode, int32 nTri, float64 xy[2 nNode], int32 tri[3 nTri])
    ../output/ramp/ramp_NNNN.sol   Solver::run snapshots, zero-padded index
                                   (Solver::writeSolution: int32 nNode, float64 t, float64 V[4 nNode])
"""
import glob

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.optimize import brentq

from plotStyle import _OKABE_ITO, _set_publication_style
_set_publication_style()

output_dir = '../output/ramp/'
gamma = 1.4

# free stream of cases/ramp.cpp: M = 2 from p and rho (the exam's T_inf = 300 K is inconsistent with them)
mach_inf = 2.0
p_inf = 1e5
rho_inf = 1.225

# geometry of rampMesh
ramp_start = 0.5
theta = np.deg2rad(8.0)
height = 1.5


def read_mesh(filename):
    """
    Read the nodes and triangles written by Mesh::writeMesh.

    Inputs:
        filename (str): path to the binary mesh file.

    Outputs:
        np.ndarray: node coordinates, shape (nNode, 2).
        np.ndarray: triangle node indices, shape (nTri, 3).
    """
    with open(filename, 'rb') as f:
        n_node, n_tri = np.fromfile(f, dtype=np.int32, count=2)
        xy = np.fromfile(f, dtype=np.float64, count=2 * n_node).reshape(n_node, 2)
        tri = np.fromfile(f, dtype=np.int32, count=3 * n_tri).reshape(n_tri, 3)
    return xy, tri


def read_solution(filename):
    """
    Read the primitive variables written by Solver::writeSolution.

    Inputs:
        filename (str): path to the binary solution file.

    Outputs:
        float: solution time t.
        np.ndarray: primitive variables (rho, u, v, p), shape (nNode, 4).
    """
    with open(filename, 'rb') as f:
        n_node = np.fromfile(f, dtype=np.int32, count=1)[0]
        t = np.fromfile(f, dtype=np.float64, count=1)[0]
        V = np.fromfile(f, dtype=np.float64, count=4 * n_node).reshape(n_node, 4)
    return t, V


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


# ---------- exact oblique shock ----------
# weak branch: theta(beta) increases from 0 at the Mach angle to theta_max, so bracket below the beta of theta_max
mach_angle = np.arcsin(1.0 / mach_inf)
betas = np.linspace(mach_angle + 1e-6, np.pi / 2 - 1e-6, 20001)
beta_max = betas[np.argmax(theta_of_beta(betas, mach_inf))]
beta = brentq(lambda b: theta_of_beta(b, mach_inf) - theta, mach_angle + 1e-6, beta_max)

mn1 = mach_inf * np.sin(beta)
p_ratio = 1.0 + 2.0 * gamma / (gamma + 1.0) * (mn1**2 - 1.0)
rho_ratio = (gamma + 1.0) * mn1**2 / ((gamma - 1.0) * mn1**2 + 2.0)
mn2 = np.sqrt((1.0 + 0.5 * (gamma - 1.0) * mn1**2) / (gamma * mn1**2 - 0.5 * (gamma - 1.0)))
mach2 = mn2 / np.sin(beta - theta)
x_reflect = ramp_start + height / np.tan(beta)

print(f'exact: beta = {np.rad2deg(beta):.3f} deg, p2/p1 = {p_ratio:.4f}, rho2/rho1 = {rho_ratio:.4f}, '
      f'M2 = {mach2:.4f}, reflection at x = {x_reflect:.3f}')

# ---------- solution ----------
xy, tri = read_mesh(output_dir + 'ramp_mesh.bin')
snapshot_files = sorted(glob.glob(output_dir + 'ramp_[0-9][0-9][0-9][0-9].sol'))
t, V = read_solution(snapshot_files[-1])
rho, u, v, p = V.T
mach = np.sqrt(u**2 + v**2) / np.sqrt(gamma * p / rho)
print(f't = {t:.5f} ({len(snapshot_files)} snapshots), nNode = {len(xy)}')

inlet = xy[:, 0] < 1e-9
print(f'inlet: max |p/p_inf - 1| = {np.abs(p[inlet] / p_inf - 1).max():.2e}, '
      f'max |M - M_inf| = {np.abs(mach[inlet] - mach_inf).max():.2e}')

# 3. steady state, with the location of the largest change
print('steady state: change in p between successive snapshots')
t_previous, V_previous = read_solution(snapshot_files[0])
for filename in snapshot_files[1:]:
    t_next, V_next = read_solution(filename)
    change = np.abs(V_next[:, 3] - V_previous[:, 3]) / p_inf
    i = np.argmax(change)
    print(f'  t = {t_previous:.4f} -> {t_next:.4f}: max {change.max():.2e} at (x, y) = ({xy[i, 0]:.2f}, {xy[i, 1]:.2f}), '
          f'rms {np.sqrt(np.mean(change**2)):.2e}')
    t_previous, V_previous = t_next, V_next

# 1. shock angle. For y <= 1.2 the first crossing from the left is the incident shock: the reflected
# shock starts at x_reflect ~ 2.5 and runs downstream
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
print(f'shock angle: measured {np.rad2deg(beta_measured):.3f} deg, exact {np.rad2deg(beta):.3f} deg, '
      f'error {np.rad2deg(beta_measured - beta):+.3f} deg')
print(f'shock line through x = {x_intercept:.4f} at y = 0 (ramp corner at {ramp_start})')

# 2. region 2: margins of 0.05 from the ramp and 0.15 from the exact shock keep the smeared shock
# (a few cells) out of the average
x, y = xy[:, 0], xy[:, 1]
y_ramp = (x - ramp_start) * np.tan(theta)
y_shock = (x - ramp_start) * np.tan(beta)
region2 = (x > 0.9) & (x < 2.0) & (y > y_ramp + 0.05) & (y < y_shock - 0.15)
flow_angle = np.arctan2(v, u)
print(f'region 2 ({region2.sum()} nodes), mean (std) vs exact:')
measured = [p[region2] / p_inf, rho[region2] / rho_inf, mach[region2], np.rad2deg(flow_angle[region2])]
exact = [p_ratio, rho_ratio, mach2, np.rad2deg(theta)]
names = ['p2/p1', 'rho2/rho1', 'M2', 'angle [deg]']
for k in range(4):
    mean = measured[k].mean()
    print(f'  {names[k]:12s} {mean:.4f} ({measured[k].std():.1e})   exact {exact[k]:.4f}   '
          f'rel. error {(mean - exact[k]) / exact[k]:+.2e}')

# ---------- figure ----------
fig, ax = plt.subplots(figsize=(5.0, 2.4))
contour = ax.tricontourf(triangulation, p / p_inf, levels=30, cmap='viridis')
# colorbar axes with the same height as the equal-aspect plot
colorbar = fig.colorbar(contour, cax=make_axes_locatable(ax).append_axes('right', size='3%', pad=0.08))
colorbar.set_label(r'Pressure $p/p_\infty$')
ax.plot([ramp_start, x_reflect], [0.0, height], 'k--', lw=1.0, label=r'Exact Incident Shock')
ax.plot(x_cross, y_levels, 'o', color='white', markersize=4, markerfacecolor='none',
        markeredgewidth=1.0, markeredgecolor=_OKABE_ITO[1], label=r'Measured $p = (p_1 + p_2)/2$')
ax.fill_between([ramp_start, 4.0], 0.0, [0.0, (4.0 - ramp_start) * np.tan(theta)],
                color='0.85', lw=0)   # shade the solid under the ramp
ax.set_xlim(0.0, 4.0)
ax.set_ylim(0.0, height)
ax.set_aspect('equal')
ax.set_xlabel(r'Position $x$')
ax.set_ylabel(r'Position $y$')
# legend above the axes: inside, it would cover the shock it labels
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8, borderaxespad=0.2)
fig.savefig('checkRamp.pdf')
