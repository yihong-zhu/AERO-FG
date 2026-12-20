import numpy as np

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