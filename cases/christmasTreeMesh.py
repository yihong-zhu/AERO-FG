"""Body-fitted triangular mesh around the Christmas tree of chipSimulation/run_tree.cu (same shape and
coordinates, in m), for cases/christmasTree.cpp.

The tree outline is the exact boundary of the union of three triangular tiers, a rectangular trunk and a
five-pointed star: their edges are sampled at spacing ds, keeping the sample points that are not inside
another piece, plus all corners and the points where the pieces intersect. Interior points come from
nested square lattices (h_near near the tree, h in the wake box, doubling outward in the far field). The points
are Delaunay-triangulated and the triangles inside the tree are removed.

Usage: python christmasTreeMesh.py <output_dir>      (writes <output_dir>/tree_input_mesh.bin)
"""
import sys
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from matplotlib.path import Path

# Tree shape (as in run_tree.cu)
xc = 0.2
tiers = [(0.08, 0.25, 0.16), (0.18, 0.35, 0.125), (0.28, 0.44, 0.09)]   # (base y, apex y, half-width)
trunk_half_width, trunk_bottom, trunk_top = 0.022, 0.035, 0.09
star_y, star_outer, star_inner = 0.445, 0.03, 0.012

# Domain and resolution
x0, x1, y0, y1 = -1.2, 3.5, -1.0, 1.5
fine_box = (-0.1, 1.3, -0.15, 0.65)     # wake box with uniform spacing h
h = 0.006
h_near = 0.003                          # within near_band of the tree
near_band = 0.03
ds = 0.003                              # spacing of the points along the tree outline
near_clearance = 0.8                    # lattice points stay > near_clearance * h_near from the outline (> ds/2, see below)
cells_per_band = 4                      # outside the wake box the spacing doubles every 4 cells

# Boundary types, as in BcType of mesh.h
wall, inlet, outlet = 0, 1, 2


def tree_pieces():
    """
    The tree as a list of closed polygons (counterclockwise), whose union is the tree.

    Inputs:
        None

    Outputs:
        list: (n, 2) vertex arrays of the three tiers, the trunk and the star.
    """
    pieces = []
    for base, apex, half_width in tiers:
        pieces.append(np.array([[xc - half_width, base], [xc + half_width, base], [xc, apex]]))
    pieces.append(np.array([[xc - trunk_half_width, trunk_bottom], [xc + trunk_half_width, trunk_bottom],
                            [xc + trunk_half_width, trunk_top], [xc - trunk_half_width, trunk_top]]))
    angles = np.pi / 2 + np.arange(10) * np.pi / 5               # tips (even) and valleys (odd)
    radii = np.where(np.arange(10) % 2 == 0, star_outer, star_inner)
    pieces.append(np.column_stack([xc + radii * np.cos(angles), star_y + radii * np.sin(angles)]))
    return pieces


def segment_intersection(a, b, c, d):
    """
    Intersection point of the segments a-b and c-d, if they cross.

    Inputs:
        a, b, c, d (np.ndarray): End points (2,).

    Outputs:
        np.ndarray or None: The intersection point, or None if the segments do not cross.
    """
    r, s = b - a, d - c
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-14:
        return None
    t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / denom
    u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return a + t * r
    return None


def inside_any(points, paths, skip=None):
    """
    Whether each point lies strictly inside any of the polygons (except polygon `skip`).

    Inputs:
        points (np.ndarray): (n, 2) points.
        paths (list): matplotlib Paths of the polygons.
        skip (int or None): Index of a polygon to ignore.

    Outputs:
        np.ndarray: (n,) bool.
    """
    inside = np.zeros(len(points), dtype=bool)
    for k, path in enumerate(paths):
        if k != skip:
            # a slightly shrunk test (radius < 0 for counterclockwise paths) so that points on an edge count as outside
            inside |= path.contains_points(points, radius=-1e-9)
    return inside


def outline_points(pieces, paths, ds):
    """
    Points along the outline of the union of the pieces: corners, piece-piece intersections, and edge
    samples at spacing about ds, all outside the other pieces.

    Inputs:
        pieces (list): Polygon vertex arrays from tree_pieces.
        paths (list): matplotlib Paths of the same polygons.
        ds (float): Sample spacing along the edges.

    Outputs:
        np.ndarray: (n, 2) outline points.
    """
    # corners and intersections first: they must be kept exactly
    corners = []
    for k, poly in enumerate(pieces):
        keep = ~inside_any(poly, paths, skip=k)
        corners.extend(poly[keep])
    for k, pk in enumerate(pieces):
        for m in range(k + 1, len(pieces)):
            pm = pieces[m]
            for a in range(len(pk)):
                for c in range(len(pm)):
                    p = segment_intersection(pk[a], pk[(a + 1) % len(pk)], pm[c], pm[(c + 1) % len(pm)])
                    if p is not None and not inside_any(p[None, :], paths)[0]:
                        corners.append(p)
    corners = np.array(corners)

    # edge samples, dropped if inside another piece or too close to a corner
    samples = []
    for k, poly in enumerate(pieces):
        for a in range(len(poly)):
            p, q = poly[a], poly[(a + 1) % len(poly)]
            n = max(1, int(np.ceil(np.linalg.norm(q - p) / ds)))
            s = (np.arange(1, n) / n)[:, None]
            pts = p + s * (q - p)
            pts = pts[~inside_any(pts, paths, skip=k)]
            samples.extend(pts)
    samples = np.array(samples)
    dist, _ = cKDTree(corners).query(samples)
    samples = samples[dist > 0.5 * ds]
    return np.vstack([corners, samples])


def lattice(spacing):
    """
    Square lattice with the given spacing, anchored at the lower-left corner of the wake box and covering
    the domain. Lattices whose spacings differ by powers of 2 are nested, so their transitions are clean.

    Inputs:
        spacing (float): Lattice spacing.

    Outputs:
        np.ndarray: (n, 2) lattice points inside the domain.
    """
    ix = np.arange(np.ceil((x0 - fine_box[0]) / spacing), np.floor((x1 - fine_box[0]) / spacing) + 1)
    iy = np.arange(np.ceil((y0 - fine_box[2]) / spacing), np.floor((y1 - fine_box[2]) / spacing) + 1)
    gx, gy = np.meshgrid(fine_box[0] + spacing * ix, fine_box[2] + spacing * iy)
    return np.column_stack([gx.ravel(), gy.ravel()])


def local_spacing(p):
    """
    Target spacing at the points: h in the wake box, doubling in successive bands of cells_per_band
    cells outside it, so the far-field triangles stay isotropic.

    Inputs:
        p (np.ndarray): (n, 2) points.

    Outputs:
        np.ndarray: (n,) spacing.
    """
    dx = np.maximum(0.0, np.maximum(fine_box[0] - p[:, 0], p[:, 0] - fine_box[1]))
    dy = np.maximum(0.0, np.maximum(fine_box[2] - p[:, 1], p[:, 1] - fine_box[3]))
    d = np.hypot(dx, dy)
    spacing = np.full(len(p), h)
    band_start, s = 0.0, h
    while band_start < np.hypot(x1 - x0, y1 - y0):
        s *= 2
        spacing[(d > band_start) & (d <= band_start + cells_per_band * s)] = s
        band_start += cells_per_band * s
    return spacing


def background_points():
    """
    Points of the wake box and the far field: each point of the nested lattices is kept where its
    spacing is the local target spacing; the outer box edges get their own points at the local spacing,
    and lattice points closer than half a spacing to them are dropped.

    Inputs:
        None

    Outputs:
        np.ndarray: (n, 2) points.
    """
    pts = []
    s = h
    while s < np.hypot(x1 - x0, y1 - y0):
        p = lattice(s)
        sp = local_spacing(p)
        p = p[np.isclose(sp, s)]
        sp = sp[np.isclose(sp, s)]
        margin = np.minimum(np.minimum(p[:, 0] - x0, x1 - p[:, 0]), np.minimum(p[:, 1] - y0, y1 - p[:, 1]))
        pts.append(p[margin > 0.5 * sp])
        s *= 2

    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    for a in range(4):
        start, end = corners[a], corners[(a + 1) % 4]
        length = np.linalg.norm(end - start)
        direction = (end - start) / length
        pos, edge = 0.0, []
        while pos < length:
            edge.append(start + pos * direction)
            pos += local_spacing((start + pos * direction)[None, :])[0]
        if len(edge) > 1 and length - np.linalg.norm(edge[-1] - start) < 0.5 * np.linalg.norm(edge[-1] - edge[-2]):
            edge.pop()
        pts.append(np.array(edge))
    return np.vstack(pts)


if __name__ == "__main__":
    out_dir = sys.argv[1]
    pieces = tree_pieces()
    paths = [Path(p) for p in pieces]
    outline = outline_points(pieces, paths, ds)
    # distances to the outline curve itself, from a 10x denser sampling of it. Lattice points are kept
    # farther than ds/2 from the curve (near_clearance * h_near > ds/2), outside the diametral circle of every outline segment, so each
    # segment is a Delaunay edge and the triangulation follows the outline exactly.
    outline_tree = cKDTree(outline_points(pieces, paths, ds / 10))

    # wake box and far field, kept out of the near band
    background = background_points()
    dist, _ = outline_tree.query(background)
    background = background[(dist > near_band) & ~inside_any(background, paths)]

    # near band: an h_near lattice nested in the wake-box one, kept clear of the outline
    near = lattice(h_near)
    near = near[(near[:, 0] > -0.1) & (near[:, 0] < 0.5) & (near[:, 1] > -0.05) & (near[:, 1] < 0.55)]
    dist, _ = outline_tree.query(near)
    near = near[(dist <= near_band) & (dist > near_clearance * h_near) & ~inside_any(near, paths)]

    points = np.vstack([outline, near, background])
    tri = Delaunay(points).simplices

    # drop the triangles inside the tree; orient all triangles counterclockwise
    p0, p1, p2 = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    centroid = (p0 + p1 + p2) / 3
    tri = tri[~inside_any(centroid, paths)]
    p0, p1, p2 = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    signed_area = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    clockwise = signed_area < 0
    tri[clockwise, 1], tri[clockwise, 2] = tri[clockwise, 2].copy(), tri[clockwise, 1].copy()

    # boundary edges: used by one triangle only, in that triangle's counterclockwise order (domain on the left)
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    key = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b_edge = edges[counts[inverse.ravel()] == 1]
    mid = 0.5 * (points[b_edge[:, 0]] + points[b_edge[:, 1]])
    b_type = np.full(len(b_edge), wall)
    b_type[(mid[:, 0] < x0 + 1e-9) | (mid[:, 1] < y0 + 1e-9) | (mid[:, 1] > y1 - 1e-9)] = inlet
    b_type[mid[:, 0] > x1 - 1e-9] = outlet

    # checks: every point used, wall edges on the true outline (both end points are outline points and the
    # midpoint is not inside the tree), triangle quality
    n_used = len(np.unique(tri))
    is_outline = np.zeros(len(points), dtype=bool)
    is_outline[:len(outline)] = True
    wall_edges = b_edge[b_type == wall]
    on_outline = is_outline[wall_edges[:, 0]] & is_outline[wall_edges[:, 1]]
    wall_length = np.linalg.norm(points[wall_edges[:, 1]] - points[wall_edges[:, 0]], axis=1)
    p0, p1, p2 = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    angles = []
    for a, b, c in [(p0, p1, p2), (p1, p2, p0), (p2, p0, p1)]:
        u, v = b - a, c - a
        angles.append(np.degrees(np.arccos(np.clip(np.sum(u * v, axis=1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1))))
    min_angle = np.min(angles, axis=0)
    print(f"points: {len(points)} (outline {len(outline)}, near {len(near)}, background {len(background)}), used: {n_used}")
    print(f"triangles: {len(tri)}, boundary edges: {len(b_edge)} (wall {len(wall_edges)})")
    print(f"wall edges with both ends on the outline: {on_outline.sum()} of {len(wall_edges)}, "
          f"wall edge length {wall_length.min():.4f} to {wall_length.max():.4f}")
    print(f"min angle: smallest {min_angle.min():.1f} deg, 1st percentile {np.percentile(min_angle, 1):.1f} deg, "
          f"median {np.median(min_angle):.1f} deg")

    with open(f"{out_dir}/tree_input_mesh.bin", "wb") as f:
        np.array([len(points), len(tri), len(b_edge)], dtype=np.int32).tofile(f)
        points.astype(np.float64).tofile(f)               # row-major (n, 2) = Eigen column-major 2 x n
        tri.astype(np.int32).tofile(f)
        b_edge.astype(np.int32).tofile(f)
        b_type.astype(np.int32).tofile(f)
    print(f"Saved {out_dir}/tree_input_mesh.bin")
