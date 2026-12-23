import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import brentq

from helper import read_mesh, read_solution, run_dir, figure_name
from plotStyle import _OKABE_ITO, _set_publication_style

y = 1.4   # gamma, read as a global inside analyticalShockTube

def analyticalShockTube(x, N, T, PL, rhoL, uL, cL, PR, rhoR, uR, cR):

    ## Exact Solution
    PLPR = PL/PR
    f = lambda P2PR: PLPR - P2PR*(1+(y-1)/(2*cL) * ( uL-uR-cR/y*(P2PR-1)/np.sqrt( (y+1)/(2*y)*(P2PR-1) + 1) ) )**(-2*y/(y-1))
    P2PR = brentq(f, 1.0, 10.0)

    P2 = P2PR*PR
    u2 = uR + cR/y*(P2PR-1)/np.sqrt( (y+1)/(2*y)*(P2PR-1) + 1)
    c2cR_sq = P2PR*((y+1)/(y-1)+P2PR)/(1+P2PR*(y+1)/(y-1))
    c2 = np.sqrt(c2cR_sq)*cR
    rho2 = y*P2/c2**2

    V_shock = uR + cR * np.sqrt((y+1)/(2*y) * (P2PR-1) + 1)

    u3 = u2
    P3 = P2
    c3 = cL + (y-1)/2 * (uL - u3)
    rho3 = y*P3/c3**2

    ## Inside expansion fan
    u_ef = lambda xt: 2/(y+1)*(xt + (y-1)/2*uL+cL)
    c_ef = lambda xt: 2/(y+1)*(xt + (y-1)/2*uL+cL)-xt
    P_ef = lambda xt: PL*(c_ef(xt)/cL)**(2*y/(y-1))
    rho_ef = lambda xt: y*P_ef(xt)/c_ef(xt)**2

    contact = u2*T
    shockwave = V_shock*T

    EF_start = (uL - cL)*T
    EF_end = (u3 - c3)*T

    EF_x = ((x>=EF_start) & (x<EF_end))
    EF_x = x[EF_x]

    ## Calculate the properties across the expansion fan
    rhoExpansion = rho_ef(EF_x/T)
    PExpansion = P_ef(EF_x/T)
    uExpansion = u_ef(EF_x/T)
    cExpansion = c_ef(EF_x/T)

    x4 = x[x<EF_start]
    x3 = x[(x>=EF_end) & (x<contact)]
    x2 = x[(x>=contact) & (x<shockwave)]
    x1 = x[x>=shockwave]

    rho = np.concatenate([np.full(len(x4), rhoL), rhoExpansion, np.full(len(x3), rho3), np.full(len(x2), rho2), np.full(len(x1), rhoR)])
    u = np.concatenate([np.full(len(x4), uL), uExpansion, np.full(len(x3), u3), np.full(len(x2), u2), np.full(len(x1), uR)])
    P = np.concatenate([np.full(len(x4), PL), PExpansion, np.full(len(x3), P3), np.full(len(x2), P2), np.full(len(x1), PR)])

    return x, rho, u, P, T, contact, shockwave, EF_start, EF_end, rhoL, PL

if __name__ == '__main__':
    _set_publication_style()
    ## Grid over [-10, 10]
    N = 10000
    x = np.linspace(-10, 10, N)
    T = 0.01

    PL = 1e5 # N/m^2
    rhoL = 1 # kg/m^3
    uL = 0 # m/s
    cL = np.sqrt(y*PL/rhoL) # m/s

    PR = 1e4 # N/m^2
    rhoR = 0.125 # kg/m^3
    uR = 0 # m/s
    cR = np.sqrt(y*PR/rhoR) # m/s

    x, rho, u, P, T, contact, shockwave, EF_start, EF_end, rhoL, PL = analyticalShockTube(x, N, T, PL, rhoL, uL, cL, PR, rhoR, uR, cR)

    nx = np.array([101, 201, 401])
    L1_error = np.zeros(len(nx))
    for i in range(len(nx)):
        n = nx[i]
        xy, tri = read_mesh(run_dir('shockTube') + f'shockTube_nx{n}_mesh.bin')
        t, V = read_solution(run_dir('shockTube') + f'shockTube_nx{n}.sol')

        # extract solution along y=0
        mask = np.abs(xy[:, 1]) < 1e-6
        V_mid = V[mask, :]
        x_mid = xy[mask, 0]
        rho_mid = V_mid[:, 0]
        u_mid = V_mid[:, 1]
        P_mid = V_mid[:, 3]

        # Calculate the L1 error
        L1_error[i] = np.sum(np.abs(P_mid - np.interp(x_mid, x, P))) / len(x_mid)

    # Check the convergence rate
    convergence_rate = np.polyfit(np.log(nx), np.log(L1_error), 1)[0]
    print(f'Convergence rate: {convergence_rate:.2f}')
    plt.figure()
    plt.loglog(nx[:i+1], L1_error[:i+1], 'o-', linewidth=2)
    plt.xlabel('Number of cells', fontsize=13)
    plt.ylabel('L1 Error of Pressure', fontsize=13)
    plt.savefig(figure_name(f'checkShockTube_L1_error_{n}.pdf'), bbox_inches='tight')

    ## Plot the results: pressure on top, density below (same order as shockTube.mp4), nx = 401
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, layout='constrained')
    exact = [P * 1e-3, rho]          # Pa -> kPa
    simulated = [P_mid * 1e-3, rho_mid]
    ylabels = [r'Pressure $p$ [kPa]', r'Density $\rho$ [kg/m$^3$]']
    ylims = [(0, PL * 1.05e-3), (0, rhoL * 1.05)]
    for k in range(2):
        ax = axes[k]
        # hollow markers below, exact line on top (zorder) so the exact solution stays visible through the 401 points
        ax.plot(x_mid, simulated[k], 'o', color=_OKABE_ITO[0], markersize=3.5, markerfacecolor='white',
                markeredgewidth=0.8, label=f'Simulation')
        ax.plot(x, exact[k], 'k-', lw=1.5, zorder=3, label='Exact')
        ax.axvline(EF_start, color=_OKABE_ITO[3], ls=':', lw=1.5, label='Expansion Head')
        ax.axvline(EF_end, color=_OKABE_ITO[3], ls='--', lw=1.5, label='Expansion Tail')
        ax.axvline(contact, color=_OKABE_ITO[2], ls='--', lw=1.5, label='Contact')
        ax.axvline(shockwave, color=_OKABE_ITO[1], ls='--', lw=1.5, label='Shock')
        ax.set_ylabel(ylabels[k])
        ax.set_ylim(ylims[k])
        ax.set_xlim(-10, 10)
    axes[-1].set_xlabel(r'$x$ [m]')
    axes[0].set_title(f'Sod Shock Tube, $t = {T * 1e3:g}$ ms')
    axes[1].legend(loc='lower left', ncol=1, fontsize=9)

    plt.savefig(figure_name('shocktube.png'), dpi=450, bbox_inches='tight')
