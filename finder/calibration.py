"""The chance of being truly empty against the truth, for Figure 2 of the paper. The same voids as in truth.py learn: the first simulations teach, the others test. But instead of ten steps it keeps a fine scale, so that the figure can draw
a smooth line. The chance itself is continuous: every void has its own.

    RULER=r00 python calibration.py large,small,vide /data <out>.npz        ten minutes with four cores. Its counts and shares are those that truth.py learn has printed

For each finder and sample, voids clear of the edges and near one: the number, the sum of the chances and the number of truly empty ones in 200 steps of the chance.
"""

import os
import sys
import numpy as np
import truth

N = 200


def main(kinds, folder, out, first=(0, 5), then=(6, 9)):
    res = dict(np.load(out)) if os.path.exists(out) else {}
    Q = {k: [] for k in kinds}
    for i, n, cap, k, t, r in truth.taught(folder, range(first[0], then[1] + 1)):
        if k in Q:
            Q[k].append((n, i, truth.clues(t), r < 0.1, np.asarray(t['clear'])))
    for k in kinds:
        n, i, X, y, ok = (
            np.concatenate([np.full(len(q[2]), q[z]) if z < 2 else q[z] for q in Q[k]]) for z in range(5)
        )
        use, test = truth.halves(n, i, first, then)
        for s in truth.SLICES + truth.THIN:
            if not (n == s).any():
                continue
            m = truth.Chance().fit(X[use & (n == s)], y[use & (n == s)])
            for tag, q in (('clear', ok), ('near', ~ok)):
                q = q & test & (n == s)
                p = m(X[q])
                b = np.minimum((p * N).astype(int), N - 1)
                res['%s|%s|%s' % (k, s, tag)] = np.array(
                    [np.bincount(b, w, N) for w in (np.ones(len(p)), p, y[q].astype(float))]
                )
                truth.report('%s, %s, %s' % (k, s, tag), p, y[q])
    np.savez(out, **res)


if __name__ == '__main__':
    main(sys.argv[1].split(','), sys.argv[2], sys.argv[3])
