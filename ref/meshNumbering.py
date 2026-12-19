# Numbering conventions of class Mesh on the unit-square example of main.cpp.
# (a) Primal mesh: vertex indices i, triangle indices t (columns of tri), and interior
#     edges e (columns of edge), each oriented i -> j with i < j.
# (b) Median-dual cells C_i, the edge normals nu~_ij (columns of nu, pointing i -> j),
#     and the boundary half-edges b (columns of bNu, outward, owned by bNode(b)).
# Data: xy, tri, bEdge as in main.cpp; edge and nu copied from the ./main output
# (Mesh step 1, run in job 56373629). bNu is computed here from the README formula
# because Mesh step 3 is not written yet. Arrows are drawn at half length; each nu~_ij
# starts at the center of its dual facet (the M_ij-G segments) so it stays inside the domain.
import numpy as np
import matplotlib.pyplot as plt

from plotStyle import _OKABE_ITO, _set_publication_style
_set_publication_style()

xy = np.array([[0.0, 1.0, 1.0, 0.0],
               [0.0, 0.0, 1.0, 1.0]])
tri = np.array([[0, 0],
                [1, 2],
                [2, 3]])
bEdge = np.array([[0, 1, 2, 3],
                  [1, 2, 3, 0]])

# from ./main
edge = np.array([[0, 1, 0, 2, 0],
                 [1, 2, 2, 3, 3]])
nu = np.array([[1/3, -1/6, 1/3, -1/3, -1/6],
               [-1/6, 1/3, 1/3, 1/6, 1/3]])

arrowScale = 0.5
cellColor = [_OKABE_ITO[0], _OKABE_ITO[1], _OKABE_ITO[2], _OKABE_ITO[3]]
domainCenter = xy.mean(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))

# ---------------- (a) primal mesh ----------------
ax = axes[0]
for e in range(edge.shape[1]):
    xi = xy[:, edge[0, e]]
    xj = xy[:, edge[1, e]]
    ax.plot([xi[0], xj[0]], [xi[1], xj[1]], 'k-', lw=1.2)
    # arrowhead just past the midpoint shows the orientation i -> j
    ax.annotate('', xy=xi + 0.6 * (xj - xi), xytext=xi + 0.4 * (xj - xi),
                arrowprops=dict(arrowstyle='-|>', color='k', lw=1.2, mutation_scale=12))
    # edge label offset to the left of i -> j
    d = (xj - xi) / np.linalg.norm(xj - xi)
    labelPos = 0.5 * (xi + xj) + 0.07 * np.array([-d[1], d[0]])
    ax.text(labelPos[0], labelPos[1], f'$e_{e}$', ha='center', va='center')

for t in range(tri.shape[1]):
    G = xy[:, tri[:, t]].mean(axis=1)
    ax.text(G[0], G[1], f'$t_{t}$', ha='center', va='center', color='0.4')

for i in range(xy.shape[1]):
    ax.plot(xy[0, i], xy[1, i], 'o', color='k', markersize=5)
    offset = 0.09 * (xy[:, i] - domainCenter) / np.linalg.norm(xy[:, i] - domainCenter)
    ax.text(xy[0, i] + offset[0], xy[1, i] + offset[1], f'${i}$', ha='center', va='center')

ax.set_title('(a) Primal mesh')

# ---------------- (b) dual cells ----------------
ax = axes[1]
# C_i is the union, over triangles attached to i, of the quads x_i, M_ij, G, M_ik
for t in range(tri.shape[1]):
    G = xy[:, tri[:, t]].mean(axis=1)
    for k in range(3):
        i = tri[k, t]
        j = tri[(k + 1) % 3, t]
        m = tri[(k + 2) % 3, t]
        quad = np.column_stack([xy[:, i], 0.5 * (xy[:, i] + xy[:, j]), G, 0.5 * (xy[:, i] + xy[:, m])])
        ax.fill(quad[0], quad[1], color=cellColor[i], alpha=0.18, lw=0)
    for k in range(3):
        Mij = 0.5 * (xy[:, tri[k, t]] + xy[:, tri[(k + 1) % 3, t]])
        ax.plot([Mij[0], G[0]], [Mij[1], G[1]], color='k', ls='--', lw=0.8)

# facet center of edge e = average over attached triangles of the M_ij-G segment midpoints
facetSum = np.zeros((2, edge.shape[1]))
facetCount = np.zeros(edge.shape[1])
for t in range(tri.shape[1]):
    G = xy[:, tri[:, t]].mean(axis=1)
    for k in range(3):
        p = tri[k, t]
        q = tri[(k + 1) % 3, t]
        e = np.where((edge[0] == min(p, q)) & (edge[1] == max(p, q)))[0][0]
        facetSum[:, e] += 0.5 * (0.5 * (xy[:, p] + xy[:, q]) + G)
        facetCount[e] += 1
facetCenter = facetSum / facetCount

for e in range(edge.shape[1]):
    xi = xy[:, edge[0, e]]
    xj = xy[:, edge[1, e]]
    ax.plot([xi[0], xj[0]], [xi[1], xj[1]], color='0.6', lw=0.8)
    start = facetCenter[:, e]
    tip = start + arrowScale * nu[:, e]
    ax.annotate('', xy=tip, xytext=start,
                arrowprops=dict(arrowstyle='-|>', color='k', lw=1.0, mutation_scale=10))
    # label beside the arrow (to its right), not past the tip, so neighbouring labels do not collide
    side = np.array([nu[1, e], -nu[0, e]]) / np.linalg.norm(nu[:, e])
    labelPos = start + 0.5 * arrowScale * nu[:, e] + 0.08 * side
    ax.text(labelPos[0], labelPos[1], rf'$\tilde\nu_{{{edge[0, e]}{edge[1, e]}}}$', ha='center', va='center',
            fontsize=9)

# half-edges 2k (owner a) and 2k+1 (owner b) of boundary edge k = a -> b, counterclockwise
for k in range(bEdge.shape[1]):
    xa = xy[:, bEdge[0, k]]
    xb = xy[:, bEdge[1, k]]
    d = xb - xa
    bNu = 0.5 * np.array([d[1], -d[0]])
    for h, start in enumerate([0.75 * xa + 0.25 * xb, 0.25 * xa + 0.75 * xb]):
        b = 2 * k + h
        ax.annotate('', xy=start + 0.5 * arrowScale * bNu, xytext=start,
                    arrowprops=dict(arrowstyle='-|>', color=_OKABE_ITO[4], lw=1.0, mutation_scale=10))
        labelPos = start + 0.75 * arrowScale * bNu
        ax.text(labelPos[0], labelPos[1], f'${b}$', ha='center', va='center', color=_OKABE_ITO[4], fontsize=9)

for i in range(xy.shape[1]):
    ax.plot(xy[0, i], xy[1, i], 'o', color=cellColor[i], markersize=5)
    inward = 0.2 * (domainCenter - xy[:, i]) / np.linalg.norm(domainCenter - xy[:, i])
    ax.text(xy[0, i] + inward[0], xy[1, i] + inward[1], f'$C_{i}$', ha='center', va='center',
            color=cellColor[i])

ax.set_title('(b) Dual cells')

for ax in axes:
    ax.set_aspect('equal')
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.25, 1.25)
    ax.set_axis_off()

fig.savefig('meshNumbering.png', dpi=300, bbox_inches='tight')   # README embeds PNG; markdown viewers do not render PDF
