"""Is a void that two samples share more often truly empty? The N largest voids of one sample, split by whether one of the other sample's 2N largest lies within 15 Mpc/h. shared.py <seed> ..."""

import sys
import numpy as np
from where import *
import lib
from sparse import L, at, voids, matter
from scipy.spatial import cKDTree

for name, z, A, B in (
    ('two samples like BOSS and DR1 red galaxies, 2.2e-4 each', 'z50', '21', '22'),
    ('red 1.2e-4 and emission-line 1.4e-4 galaxies, z 0.8-1.1', 'z95', '41', '51'),
):
    for sm in (1.0, 0.6):
        P = [
            (
                matter(UNI + 'E' + s + z),
                *(voids(lib.galaxies(UNI + 'E%s%s_g%s.f32' % (s, z, i), 2, 1.0)[0], sm) for i in (A, B)),
            )
            for s in sys.argv[1:]
        ]
        for N in (300, 1000):
            R = []
            for (T, q10), a, b in P:
                for p, q in ((a, b), (b, a)):
                    m = np.isfinite(
                        cKDTree(np.mod(q[: 2 * N], L), boxsize=L).query(
                            np.mod(p[:N], L), distance_upper_bound=15.0
                        )[0]
                    )
                    e = at(T, p[:N]) < q10
                    R.append((m.mean(), e[m].mean(), e[~m].mean(), e.mean()))
            print(
                '%-57s smoothing %.1f, largest %4d per cube: shared %.2f | truly empty: shared %.2f, not shared %.2f, all %.2f'
                % (name, sm, N, *np.mean(R, 0)),
                flush=True,
            )
