"""Do the same voids come back when the grid moves? As test_grid.py, for samples that it does not have: the two dense ones, and a second one for comparison. Run on 31 December 2026, after the real surveys had been read.

python test_shift.py /data [names]"""

import sys
import numpy as np
from scipy.spatial import cKDTree
import voids
import surveys
import catalog

if __name__ == '__main__':
    F = sys.argv[1]
    for n in sys.argv[2:] or ('SDSS', 'BGS20', 'LRG2'):
        P = [surveys.load(n, c, F) for c in (('SGC',) if n == 'LRG2' else surveys.CAPS)]
        l = catalog.spacing(n, F)
        for kind, s in (('large', l), ('small', 0.6 * l)):
            S = [voids.Sample(p.g, p.r, p.wg, p.wr, p.outline) for p in P]
            A = [q.find(sigma=s)['pos'] for q in S]
            clear = [p.outline.cover(a, 2 * l) >= 0.9 for p, a in zip(P, A)]
            for step in (0.25, 0.37):
                B = [q.find(sigma=s, shift=step)['pos'] for q in S]
                d = [cKDTree(b).query(a)[0] < 1 for a, b in zip(A, B)]
                e = np.concatenate([cKDTree(a).query(b)[0] < 1 for a, b in zip(A, B)])
                d, c = np.concatenate(d), np.concatenate(clear)
                print(
                    '%-6s %s: grid moved by %.2f cells, %.4f of %d voids come back within 1 Mpc/h (clear of the edges: %.4f of %d), and %.4f of the new %d were there before'
                    % (n, kind, step, d.mean(), len(d), d[c].mean(), c.sum(), e.mean(), len(e)),
                    flush=True,
                )
