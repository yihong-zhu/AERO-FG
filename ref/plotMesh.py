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

filename = '../output/rectangularMesh.bin'
with open(filename, 'rb') as f:
    nNode, nTri = np.fromfile(f, dtype=np.int32, count=2)
    xy = np.fromfile(f, dtype=np.float64, count=2 * nNode).reshape(nNode, 2)
    tri = np.fromfile(f, dtype=np.int32, count=3 * nTri).reshape(nTri, 3)

# figure width fixed, height from the domain aspect ratio
width = xy[:, 0].max() - xy[:, 0].min()
height = xy[:, 1].max() - xy[:, 1].min()
fig, ax = plt.subplots(figsize=(5.0, max(1.0, 5.0 * height / width)))

ax.triplot(xy[:, 0], xy[:, 1], tri, color='k', lw=0.5)
ax.plot(xy[:, 0], xy[:, 1], 'o', color='k', markersize=1.5)

ax.set_aspect('equal')
ax.set_axis_off()

fig.savefig('meshview.pdf', bbox_inches='tight')
