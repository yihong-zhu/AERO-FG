"""
Blasius check of the laminar flat plate (cases/flatPlate.cpp, M = 0.3, Re_L = 1e5), last snapshot:
    (a) u/U_inf against f'(eta), eta = y sqrt(U_inf / (nu x)), at x = 0.25, 0.5, 0.75;
    (b) skin friction Cf sqrt(Re_x) along the plate against 2 f''(0) = 0.664.
Blasius: f''' + f f'' / 2 = 0, f(0) = f'(0) = 0, f'(inf) = 1, solved by shooting on f''(0).

Figure checkFlatPlate.pdf: panels (a) and (b).

Run after cases/flatPlate (or _gpu) has written flatPlate_mesh.bin and flatPlate_NNNN.sol.
Usage, from checks/: python checkFlatPlate.py [cpu|gpu]   (reads ../output/flatPlate/<cpu|gpu>/, default cpu)
"""
import glob

import numpy as np
from matplotlib import pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from helper import read_mesh, read_solution, run_dir, figure_name
from plotStyle import _OKABE_ITO, _set_publication_style
_set_publication_style()

# free stream of cases/flatPlate.cpp (nondimensional, rho = 1, c = 1)
rho_inf = 1.0
u_inf = 0.3
Re = 1e5
nu = u_inf * 1.0 / Re
stations = [0.25, 0.5, 0.75]

# ---------- Blasius ----------
eta_max = 10.0
rhs = lambda eta, f: [f[1], f[2], -0.5 * f[0] * f[2]]
shoot = lambda fpp0: solve_ivp(rhs, [0, eta_max], [0, 0, fpp0], rtol=1e-11, atol=1e-12).y[1, -1] - 1.0
fpp0 = brentq(shoot, 0.1, 1.0, xtol=1e-14)
blasius = solve_ivp(rhs, [0, eta_max], [0, 0, fpp0], dense_output=True, rtol=1e-11, atol=1e-12)

# ---------- solution, on the structured grid: node k = j * nx + i ----------
xy, tri = read_mesh(run_dir('flatPlate') + 'flatPlate_mesh.bin')
t, V = read_solution(sorted(glob.glob(run_dir('flatPlate') + 'flatPlate_[0-9][0-9][0-9][0-9].sol'))[-1])
nx = np.sum(xy[:, 1] == 0.0)
x = xy[:nx, 0]
y = xy[::nx, 1]
u = V[:, 1].reshape(-1, nx)
print(f't = {t:.3f}, f\'\'(0) = {fpp0:.6f}')

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), layout='constrained')

# (a) velocity profiles
ax = axes[0]
eta = np.linspace(0, 8, 400)
ax.plot(eta, blasius.sol(eta)[1], 'k-', lw=1.0, label='Blasius')
for k in range(len(stations)):
    i = np.argmin(np.abs(x - stations[k]))
    eta_sim = y * np.sqrt(u_inf / (nu * x[i]))
    inside = eta_sim <= 8
    error = np.max(np.abs(u[inside, i] / u_inf - blasius.sol(eta_sim[inside])[1]))
    print(f'x = {x[i]:.2f}: max |u/U - f\'| = {error:.2e} over eta <= 8')
    ax.plot(eta_sim[inside], u[inside, i] / u_inf, 'o', color=_OKABE_ITO[k], markersize=4,
            markerfacecolor='white', markeredgewidth=1.0, label=f'$x = {x[i]:g}$')
ax.set_xlabel(r'Similarity Variable $\eta$')
ax.set_ylabel(r'Velocity $u/U_\infty$')
ax.legend(loc='lower right')

# (b) skin friction: du/dy at the wall from the one-sided second-order difference through u = 0, u1, u2
plate = x > 0
h1 = y[1]
h2 = y[2] - y[1]
dudy = (u[1] * (h1 + h2)**2 - u[2] * h1**2) / (h1 * h2 * (h1 + h2))
cf_sqrt_re = nu * rho_inf * dudy / (0.5 * rho_inf * u_inf**2) * np.sqrt(u_inf * np.maximum(x, 1e-12) / nu)
for xs in stations:
    i = np.argmin(np.abs(x - xs))
    print(f'x = {x[i]:.2f}: Cf sqrt(Re_x) = {cf_sqrt_re[i]:.4f}, Blasius {2 * fpp0:.4f}, '
          f'rel. error {cf_sqrt_re[i] / (2 * fpp0) - 1:+.2e}')
ax = axes[1]
ax.plot(x[plate], cf_sqrt_re[plate], '-', color=_OKABE_ITO[0], label='Simulation')
ax.axhline(2 * fpp0, color='k', ls='--', lw=1.0, label=r'Blasius $0.664$')
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.0)
ax.set_xlabel(r'Position $x$')
ax.set_ylabel(r'Skin Friction $C_f \sqrt{Re_x}$')
ax.legend(loc='lower right')

fig.savefig(figure_name('checkFlatPlate.pdf'))
