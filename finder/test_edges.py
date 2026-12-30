"""How close to an edge can a void be? DR1's tiles, against the same simulated galaxies in a sky without gaps. test_edges.py <slice> <universe> ...  (data/round3)
'lost' is the share of a sphere around the void that lies outside the survey. Truly empty: the matter within 20 Mpc/h is among the emptiest tenth of all places.
"""

import sys
import os
import warnings
import numpy as np

sys.path.append(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'benchmark', 'round3')
)
warnings.simplefilter('ignore')
import voids
from outline import Outline
from where import *
import patchy
from sparse import at, matter
from scipy.spatial import cKDTree

name = sys.argv[1]
z = 'z95' if name in ('LRG3', 'LRG+ELG') else 'z50'
BINS = (0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.01)
res = {}
for u in sys.argv[2:]:
    T, q10 = matter(UNI + 'E' + u + z)
    for cap in ('NGC', 'SGC'):
        (g0, x0, g1, x1), F, n, r0, r1 = patchy.skies(name, cap, 'E' + u)
        tile = n > 0
        on = lambda x: tile[patchy.sky(x)[0]]
        A, B = Outline(F, r0, r1), Outline(tile, r0, r1)
        s = (B.volume() / len(g1)) ** (1 / 3)
        for sm in (1.0, 0.6):
            v0 = voids.Sample(g0, x0, outline=A).find(sigma=sm * s)
            for nm, v in (
                ('without', v0),
                ('gaps', voids.Sample(g0[on(g0)], x0[on(x0)], outline=B).find(sigma=sm * s)),
                ('DR1', voids.Sample(g1, x1, outline=B).find(sigma=sm * s)),
            ):
                p = v['pos']
                k = B.inside(p)
                p = p[k]
                res.setdefault((sm, nm), []).append(
                    (
                        at(T, p) < q10,
                        cKDTree(v0['pos']).query(p)[0] < 10.0,
                        *[1 - B.cover(p, R) for R in (20.0, 30.0, 40.0)],
                    )
                )
    print('universe', u, 'done', flush=True)
print('%s, spacing %.1f' % (name, s))
for sm in (1.0, 0.6):
    for i, R in enumerate((20, 30, 40)):
        E, _, *L = (np.concatenate(q) for q in zip(*res[sm, 'without']))
        for nm in ('gaps', 'DR1'):
            e, h, *l = (np.concatenate(q) for q in zip(*res[sm, nm]))
            print(
                '%s, sphere of %d, %-4s' % ('large' if sm == 1 else 'small', R, nm),
                '| lost: voids, truly empty / same places without, found without within 10 Mpc/h |',
                ' | '.join(
                    (
                        '%g-%g: %5d %.2f/%.2f %.2f'
                        % (a, b, k.sum() / len(sys.argv[2:]), e[k].mean(), E[K].mean(), h[k].mean())
                        if (k := (l[i] >= a) & (l[i] < b)).sum() > 30
                        and (K := (L[i] >= a) & (L[i] < b)).sum() > 30
                        else '%g-%g: -' % (a, b)
                    )
                    for a, b in zip(BINS, BINS[1:])
                ),
            )
