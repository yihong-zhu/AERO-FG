"""
Order-of-accuracy check with the isentropic vortex (cases/isentropicVortex.cpp): L1 error of rho, u, v, p
at the final time against the exact solution (the initial vortex translated by (uinf, vinf) t), over the
mesh sweep, with the observed rate between successive meshes. Expect about 2 with the limiter off.

Figure checkVortex.pdf: L1 error vs h with a slope-2 reference line.

Run after cases/isentropicVortex (or _gpu) has written vortex_nx<N>.sol and _mesh.bin.
Usage, from checks/: python checkVortex.py [cpu|gpu]   (reads ../output/vortex/<cpu|gpu>/, default cpu)
"""
import numpy as np
from matplotlib import pyplot as plt

from helper import read_mesh, read_solution, run_dir, figure_name
from plotStyle import _OKABE_ITO, _set_publication_style
_set_publication_style()

gamma = 1.4
nx = np.array([101, 201, 401])
h = 20.0 / (nx - 1)

# vortex parameters of cases/isentropicVortex.cpp
x0 = -1.0
y0 = 0.0
beta = 5.0
uinf = 0.5
vinf = 0.0


def exact_vortex(x, y, t):
    """
    Exact isentropic vortex (nondimensional, rho_inf = p_inf = 1) convected with the free stream.

    Inputs:
        x (np.ndarray): node x coordinates.
        y (np.ndarray): node y coordinates.
        t (float): time.

    Outputs:
        np.ndarray: primitive variables (rho, u, v, p), shape (nNode, 4).
    """
    dx = x - (x0 + uinf * t)
    dy = y - (y0 + vinf * t)
    f = np.exp(0.5 * (1.0 - dx**2 - dy**2))
    T = 1.0 - (gamma - 1.0) * beta**2 / (8.0 * gamma * np.pi**2) * f**2
    rho = T**(1.0 / (gamma - 1.0))
    u = uinf - beta / (2.0 * np.pi) * f * dy
    v = vinf + beta / (2.0 * np.pi) * f * dx
    return np.column_stack([rho, u, v, rho**gamma])


# mean over nodes = L1 norm / domain area on these uniform meshes, up to the boundary nodes (where the error is ~0)
L1_error = np.zeros((len(nx), 4))
for i in range(len(nx)):
    xy, tri = read_mesh(run_dir('vortex') + f'vortex_nx{nx[i]}_mesh.bin')
    t, V = read_solution(run_dir('vortex') + f'vortex_nx{nx[i]}.sol')
    L1_error[i] = np.mean(np.abs(V - exact_vortex(xy[:, 0], xy[:, 1], t)), axis=0)

rate = np.log(L1_error[:-1] / L1_error[1:]) / np.log(h[:-1] / h[1:])[:, None]
names = [r'$\rho$', '$u$', '$v$', '$p$']
print('nx     L1(rho)    L1(u)      L1(v)      L1(p)')
for i in range(len(nx)):
    print(f'{nx[i]:<6d} ' + ' '.join(f'{e:.3e} ' for e in L1_error[i]))
print('rates between successive meshes (rho, u, v, p):')
print(np.round(rate, 2))

fig, ax = plt.subplots(figsize=(5.0, 3.5))
for k in range(4):
    ax.loglog(h, L1_error[:, k], 'o-', color=_OKABE_ITO[k], markersize=5, markerfacecolor='white',
              markeredgewidth=1.2, label=names[k])
# slope-2 reference anchored below the finest-mesh errors, so it stays under the data (rates are >= 2)
ax.loglog(h, 0.5 * L1_error[-1].min() * (h / h[-1])**2, 'k--', lw=1.0, label='Slope 2')
ax.set_xticks(h)
ax.set_xticks([], minor=True)
ax.set_xticklabels([f'{v:g}' for v in h])
ax.set_xlabel(r'Mesh Size $h$')
ax.set_ylabel(r'$L_1$ Error')
ax.legend()
fig.savefig(figure_name('checkVortex.pdf'))
