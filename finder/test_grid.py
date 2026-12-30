"""Do the voids stay when only the grid moves? test_grid.py <sample> [cap], on the simulated surveys of benchmark/round3 (data/round3). 'found again' means within that many Mpc/h."""

import sys
import os
import time
import resource
import warnings
import numpy as np

sys.path.append(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'benchmark', 'round3')
)
warnings.simplefilter('ignore')
import voids
from outline import Outline
from scipy.spatial import cKDTree


def report(name, g, r, O):
    print('%s: %d galaxies' % (name, len(g)), flush=True)
    voids.Sample(g[::50], r[::50]).find(2.0)  # compile first
    for smooth in (1.0, 0.6):
        S = voids.Sample(g, r, outline=O)
        t = time.time()
        a = S.find(smooth)
        t = time.time() - t
        c = O.cover(a['pos'], 30.0) > 0.95
        big = np.zeros(len(c), bool)
        big[np.argsort(np.where(c, -a['r_core'], 0))[:300]] = 1
        print(
            '  smoothed over %.1f of a spacing (%.1f Mpc/h): %d voids, %d clear of the edges, %.1f s, %.1f GB, starts that did not arrive %.2f%%'
            % (
                smooth,
                a['sigma'],
                len(c),
                c.sum(),
                t,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1e9 if sys.platform == 'darwin' else 1e6),
                100 * (S.ends[0] + S.ends[-3]) / sum(S.ends.values()),
            ),
            flush=True,
        )
        for shift in (0.25, 0.5, 0.13):
            b = voids.Sample(g, r, outline=O).find(smooth, shift=shift)
            d, j = cKDTree(b['pos']).query(a['pos'])
            R = np.abs(b['r_core'][j] / np.maximum(a['r_core'], 1e-9) - 1)[c & (d < 1)]
            print(
                '    grid moved by %.2f cells: found again within 1 / 5 Mpc/h: all %.3f / %.3f, clear of the edges %.3f / %.3f, largest 300 of those %.3f / %.3f; their size changes by %.1f%% (median), %.1f%% (worst tenth)'
                % (
                    shift,
                    *[(d[k] < q).mean() for k in (d < 1e9, c, big) for q in (1, 5)],
                    *(100 * np.percentile(R, [50, 90])),
                ),
                flush=True,
            )


if __name__ == '__main__':
    if sys.argv[1].endswith('.npz'):
        d = np.load(sys.argv[1])
        report(
            os.path.basename(sys.argv[1]),
            d['g'].astype('f8'),
            d['r'].astype('f8'),
            Outline(d['mask'], *d['lim']),
        )
    else:
        import mocks

        g, r, m, r0, r1 = mocks.sample(sys.argv[1], (sys.argv[2:] + ['NGC'])[0])
        report(sys.argv[1], g, r, Outline(m, r0, r1))
