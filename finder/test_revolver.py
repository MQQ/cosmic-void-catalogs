"""How different is our finder from REVOLVER's grid method? Both search the same simulated surveys: REVOLVER as published, and ours as we use it, with one galaxy spacing.

    python test_revolver.py U101,U102,U103        half a minute for each

The surveys are those of benchmark/round2: a plain patch of 2,400 square degrees at z = 0.43 to 0.70, with galaxies like DESI's red ones, seen in redshift space. All voids that count are clear of the edges (90% of a sphere of two
galaxy spacings inside). Two voids are the same when their centers lie within half a smoothing length. For the scale: how many voids each code finds again when only the random points change, and how many agree by chance.
"""

import os
import sys
import re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT + '/benchmark/round2', ROOT + '/benchmark']
import survey as S
import voids
from outline import Outline
from scipy.spatial import cKDTree

near = lambda a, b: cKDTree(b).query(a)[0]
alone = lambda c, d: (cKDTree(c).query(c, k=2)[0][:, 1] < d).mean()


def lattice(m, step):
    """a cubic lattice over the survey, instead of random points"""
    hi = S.OBS + np.array([S.RMAX, 0.53 * S.RMAX, 0.37 * S.RMAX])
    lo = S.OBS + np.array([S.RMIN * 0.8, -0.53 * S.RMAX, -0.37 * S.RMAX])
    q = np.stack(np.meshgrid(*[np.arange(a, b, step) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(
        -1, 3
    )
    return q[S.comp(q, m) > 0] - S.OBS


def main(names):
    m = S.footprint('full')
    R = {}
    N = []
    add = lambda k, d, s: R.setdefault(k, []).append(d / s)
    for u in names:
        x, y = S.mock(u, 'g1', m, False)
        y2 = S.mock(u, 'g1', m, False, seed=2)[1]
        O = Outline(m > 0, S.RMIN, S.RMAX)
        go = lambda y, t: S.run_revolver(x, y, m, t + u)
        r1, r2 = go(y, 'test_'), go(y2, 'test2_')
        length = float(
            re.search(r'Smoothing scale \[Mpc/h\]: ([\d.]+)', open(S.W + 'rev_test_%s/run.log' % u).read())[1]
        )
        A, B, M = (
            voids.Sample(x - S.OBS, q, outline=O)
            for q in (
                y - S.OBS,
                y2 - S.OBS,
                lattice(m, 0.3 * voids.Sample(x - S.OBS, y - S.OBS, outline=O).spacing),
            )
        )
        s = A.spacing
        clear = lambda c: c[O.cover(c, 2 * s) >= 0.9]
        ours, ra, rb, same = (q['pos'] for q in (M.find(1.0), A.find(1.0), B.find(1.0), A.find(sigma=length)))
        r1c, r2c = r1['pos'] - S.OBS, r2['pos'] - S.OBS
        d = r1['raw'][:, 5]
        one = r1c[voids.distinct(r1c, d, 10.0)[0]]
        c = clear(ours)
        N.append((len(c), len(clear(r1c)), len(clear(one)), alone(clear(r1c), 10), alone(c, 10)))
        print(
            '%s: %d galaxies, spacing %.1f Mpc/h, REVOLVER smooths over %.1f | clear of the edges: ours %d, REVOLVER %d; %d of these without those closer than 10 Mpc/h to a deeper one | another one within 10 Mpc/h: ours %.2f, REVOLVER %.2f'
            % (u, len(x), s, length, *N[-1][:3], N[-1][4], N[-1][3]),
            flush=True,
        )
        add('our voids that REVOLVER has too', near(c, r1c), s)
        add('  ours with its random points and its smoothing length', near(clear(same), r1c), s)
        add(
            '  our larger half',
            near(
                c[
                    M.find(1.0)['r_core'][O.cover(ours, 2 * s) >= 0.9]
                    > np.median(M.find(1.0)['r_core'][O.cover(ours, 2 * s) >= 0.9])
                ],
                r1c,
            ),
            s,
        )
        add("REVOLVER's voids that we have too", near(clear(r1c), ours), s)
        add('REVOLVER again, other random points', near(clear(r1c), r2c), s)
        add('ours again, both with random points, others the second time', near(clear(ra), rb), s)
        add('ours again, with random points instead of the smooth map', near(c, ra), s)
        add('by chance: our voids mirrored, and REVOLVER', near(clear(ours * np.array([1, -1, 1])), r1c), s)
    print('all: ours %d, REVOLVER %d, without near doubles %d' % tuple(np.sum(N, 0)[:3]))
    for k, d in R.items():
        d = np.concatenate(d)
        print(
            '%-60s %6d voids | within 0.3 smoothing lengths %.3f, half %.3f, 0.79: %.3f, one %.3f'
            % (k, len(d), *[(d < t).mean() for t in (0.3, 0.5, 0.79, 1.0)]),
            flush=True,
        )


if __name__ == '__main__':
    main(sys.argv[1].split(','))
