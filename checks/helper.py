import os
import sys

import numpy as np


def run_dir(case):
    """
    Output directory of a case, for the CPU or GPU run chosen by the first command-line argument
    (python checkRamp.py gpu); cpu when no argument is given.

    Inputs:
        case (str): case directory name under output/, e.g. 'ramp'.

    Outputs:
        str: '../output/<case>/<cpu|gpu>/'.
    """
    device = 'cpu'
    if len(sys.argv) > 1:
        device = sys.argv[1]
    return f'../output/{case}/{device}/'


def figure_name(name):
    """
    Figure file name for the run chosen by the first command-line argument: unchanged for the CPU run,
    with a _gpu suffix for the GPU run, so GPU figures do not overwrite CPU ones.

    Inputs:
        name (str): figure file name, e.g. 'checkRamp.pdf'.

    Outputs:
        str: name, or e.g. 'checkRamp_gpu.pdf'.
    """
    if len(sys.argv) > 1 and sys.argv[1] == 'gpu':
        stem, ext = os.path.splitext(name)
        return stem + '_gpu' + ext
    return name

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