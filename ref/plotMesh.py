# Plot a triangular mesh: nodes and edges only.
# Usage: python plotMesh.py <mesh.bin>   ->   <mesh>.pdf
# Input: binary file written by Mesh::writeMesh (native byte order):
#   int32 nNode, int32 nTri,
#   float64 xy[2*nNode]  (x0, y0, x1, y1, ...: Eigen 2 x nNode, column-major),
#   int32 tri[3*nTri]    (n0, n1, n2 of each triangle, 0-based: Eigen 3 x nTri, column-major)
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from plotStyle import _set_publication_style
_set_publication_style()

filename = '../output/shockTube/shockTube_nx301_mesh.bin'
with open(filename, 'rb') as f:
    nNode, nTri = np.fromfile(f, dtype=np.int32, count=2)
    xy = np.fromfile(f, dtype=np.float64, count=2 * nNode).reshape(nNode, 2)
    tri = np.fromfile(f, dtype=np.int32, count=3 * nTri).reshape(nTri, 3)

# zoom window: the full 300 x 30-cell mesh is ~1.2 pt per cell at 5 in wide, so lines and markers merge into black
x_window = (-1.0, 1.0)
y_window = (-1.0, 0.0)
centroid = xy[tri].mean(axis=1)
inside = (centroid[:, 0] > x_window[0]) & (centroid[:, 0] < x_window[1]) & \
         (centroid[:, 1] > y_window[0]) & (centroid[:, 1] < y_window[1])
in_window = (xy[:, 0] >= x_window[0]) & (xy[:, 0] <= x_window[1]) & \
            (xy[:, 1] >= y_window[0]) & (xy[:, 1] <= y_window[1])

width = x_window[1] - x_window[0]
height = y_window[1] - y_window[0]
fig, ax = plt.subplots(figsize=(5.0, 5.0 * height / width))

ax.triplot(xy[:, 0], xy[:, 1], tri[inside], color='k', lw=0.5)
ax.plot(xy[in_window, 0], xy[in_window, 1], 'o', color='k', markersize=2.0)

ax.set_aspect('equal')
ax.set_axis_off()

fig.savefig('meshview.pdf', bbox_inches='tight')
