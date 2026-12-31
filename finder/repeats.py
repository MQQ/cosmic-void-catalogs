"""The observers of our own mocks (recipes.py) look out from a place inside a cube of 2 Gpc/h, which repeats itself. How much of a survey's volume do they see more than once? Written on 31 December 2026.

python repeats.py /data"""

import sys
import numpy as np
import surveys
import universes

key = lambda k, m: (k[:, 0] * m + k[:, 1]) * m + k[:, 2]

if __name__ == '__main__':
    for n in list(surveys.SLICES)[:8]:
        P = []
        for c in surveys.CAPS:  # the survey's volume in cells of 10 Mpc/h
            r = surveys.load(n, c, sys.argv[1]).r
            u = np.unique(key(np.floor(r / 10.0).astype(np.int64) + 1000, 2000))
            P.append(np.stack([u // 2000 // 2000, u // 2000 % 2000, u % 2000], 1) * 10.0 - 10000.0 + 5.0)
        p = np.concatenate(P)
        out = []
        for phase, view in np.ndindex(10, 4):
            turn, shift = universes.frame(phase, view)
            y = p @ turn - shift
            k = key(np.floor(np.mod(y, 2000.0) / 10.0).astype(np.int64) % 200, 200)
            o = np.argsort(k)
            q = k[o]
            first = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
            far = (np.maximum.reduceat(p[o], first) - np.minimum.reduceat(p[o], first)).max(
                1
            ) > 100  # two places of the survey, more than 100 Mpc/h apart, in the same cell of the cube
            out.append(np.diff(np.r_[first, len(q)])[far].sum() / len(q))
        print(
            '%-8s %.3f (Gpc/h)^3, seen more than once: %.3f +- %.3f of it (scatter between the 40 observers %.3f)'
            % (n, len(p) * 1e-6, np.mean(out), np.std(out) / 40**0.5, np.std(out)),
            flush=True,
        )
