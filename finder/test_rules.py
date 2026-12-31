"""voids.py with REVOLVER's own rules, against REVOLVER itself, in the same simulated box of galaxies: one low point for every cell that is lower than the six cells that share a face with it, REVOLVER's cells, one galaxy spacing of
smoothing, the centre of the cell as the centre of the void. This tests the parts of voids.py that lead to a list: how galaxies are put on the grid, the smoothing, and the search for low points. The box is periodic, voids.py knows no
periodic boxes, so it gets copies of the galaxies around it.

    VOIDS_WORK=data/round2 python finder/test_rules.py [U101 ...]        (on the Mac: needs REVOLVER in build/, and the universes of benchmark/round2)
"""

import os
import sys
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
[sys.path.insert(0, os.path.join(HERE, '..', q)) for q in ('benchmark', 'benchmark/round2')]
import lib
import fnd
import voids
from paths import UNI

L = 1024.0


def ours(x):
    """the low points of a periodic box by REVOLVER's rules, from the routines of voids.py"""
    s = (L**3 / len(x)) ** (1 / 3)
    n = int(L / (0.310175 * s))
    h = L / n
    m = int(np.ceil(6 * s / h))
    lo = np.full(3, -(m + 0.5) * h)
    N = n + 2 * m  # a cell's centre lies at a multiple of h, as in REVOLVER
    k = np.arange(-1, 2) * L
    y = np.concatenate(
        [
            q[((q > -(m + 1) * h) & (q < L + (m + 1) * h)).all(1)]
            for q in (x + np.array([a, b, c]) for a in k for b in k for c in k)
        ]
    )
    f = voids.gauss(voids.deposit(y, np.ones(len(y)), N, N, N, lo, h), s, h) / (len(x) * (h / L) ** 3) - 1
    i = np.concatenate(voids._minima(f, 1))
    p = (np.stack([i // (N * N), i // N % N, i % N], 1) - m) * h
    return p[((p > -0.5 * h) & (p < L - 0.5 * h)).all(1)] % L, s


if __name__ == '__main__':
    for u in sys.argv[1:] or ('U101', 'U102', 'U103'):
        x = np.mod(np.asarray(lib.galaxies(UNI + u + '_g1.f32', 2, 1.0)[0], 'f8'), L)
        p, s = ours(x)
        r = np.mod(fnd.voxel(x, L)[:, :3], L)
        d = cKDTree(p, boxsize=L).query(r)[0]
        e = cKDTree(r, boxsize=L).query(p)[0]
        print(
            '%s: %d galaxies, spacing %.2f Mpc/h. REVOLVER finds %d voids, voids.py %d. Within 0.01 Mpc/h: %.2f%% of REVOLVER\'s, %.2f%% of ours; within 1 Mpc/h %.2f%% and %.2f%%'
            % (u, len(x), s, len(r), len(p), *(100 * (q < t).mean() for t in (0.01, 1) for q in (d, e))),
            flush=True,
        )
