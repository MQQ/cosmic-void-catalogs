"""Which holes in a survey hurt its voids? Round holes of one size are punched into a simulated BOSS until they take 8% of its area, in the galaxies and in the random points.
test_holes.py <slice> <universe> ...  (data/round3). Only voids whose 30 Mpc/h sphere is clear of the survey's outer edge. 'lost' is the share of that sphere that the holes take.
Truly empty: the matter within 20 Mpc/h is among the emptiest tenth of all places. 'without': voids of the survey without holes, at places with the same share lost.
"""

import sys
import os
import warnings
import numpy as np
import healpy as hp

sys.path.append(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'benchmark', 'round3')
)
warnings.simplefilter('ignore')
import voids
from outline import Outline
from where import *
import mocks
from sparse import at, matter
from scipy.spatial import cKDTree

name = sys.argv[1]
kind, z0, z1, _ = mocks.SAMPLES[name]
r0, r1 = float(mocks.dist(z0)), float(mocks.dist(z1))
mid = ((r0**3 + r1**3) / 2) ** (1 / 3)
m = mocks.rate(kind, 'NGC')[1]
N2 = 1024
big = hp.ud_grade(m.astype(float), N2) > 0.5
C2 = np.array(hp.pix2vec(N2, np.arange(hp.nside2npix(N2)))).T
full = Outline(big, r0, r1)
BINS = (0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01)
res = {}
unit = lambda x: x / np.sqrt((x**2).sum(1))[:, None]
for u in sys.argv[2:]:
    T, q10 = matter(UNI + 'E' + u + 'z50')
    g, r = mocks.make(kind, 'NGC', z0, z1, [UNI + 'E%sz50_g11.f32' % u])
    s = (full.volume() / len(g)) ** (1 / 3)
    base = {sm: voids.Sample(g, r, outline=full).find(sigma=sm * s) for sm in (1.0, 0.6)}
    for deg in (0.25, 0.5, 1.0, 2.0, 4.0):
        rng = np.random.default_rng(int(u))
        a = np.radians(deg / 2)
        k = rng.choice(
            np.flatnonzero(big), int(0.0834 * big.mean() * 4 * np.pi / (2 * np.pi * (1 - np.cos(a))))
        )
        t = cKDTree(C2[k])
        out = lambda x: np.isinf(t.query(unit(x), distance_upper_bound=2 * np.sin(a / 2), workers=4)[0])
        H = Outline(big & out(C2), r0, r1)
        x, y = g[out(g)], r[out(r)]
        for sm in (1.0, 0.6):
            v = voids.Sample(x, y, outline=Outline(big, r0, r1)).find(sigma=sm * s)
            for nm, w in (('with', v), ('without', base[sm])):
                p = w['pos']
                k = full.cover(p, 30.0) > 0.95
                p = p[k]
                f = np.clip(1 - H.cover(p, 30.0) / full.cover(p, 30.0), 0, 1)
                e = at(T, p) < q10
                near = cKDTree(base[sm]['pos']).query(p)[0] < 10.0
                big3 = w['r_core'][k] > np.median(w['r_core'][k])
                res.setdefault((deg, sm, nm), []).append((f, e, near, big3))
    print('universe', u, 'done', flush=True)
print('%s, distance of the middle %.0f Mpc/h, spacing %.1f' % (name, mid, s))
print(
    'hole: degrees, Mpc/h | voids | by share lost %s: number of voids, truly empty with holes / same places without, found within 10 Mpc/h in the survey without holes'
    % (BINS,)
)
for (deg, sm, nm), v in res.items():
    if nm == 'without':
        continue
    f, e, n, b = (np.concatenate(q) for q in zip(*v))
    F, E, _, B = (np.concatenate(q) for q in zip(*res[deg, sm, 'without']))
    row = []
    for a, c in zip(BINS, BINS[1:]):
        k, K = (f >= a) & (f < c), (F >= a) & (F < c)
        row.append(
            '%5d %.2f/%.2f %.2f' % (k.sum() / len(sys.argv[2:]), e[k].mean(), E[K].mean(), n[k].mean())
            if k.sum() > 30 and K.sum() > 30
            else '%5d     -         ' % (k.sum() / len(sys.argv[2:]))
        )
    print(
        '%.2f %5.1f | %s | %s | all %.3f/%.3f, larger half %.3f/%.3f'
        % (
            deg,
            np.radians(deg) * mid,
            'large' if sm == 1 else 'small',
            ' | '.join(row),
            e.mean(),
            E.mean(),
            e[b].mean(),
            E[B].mean(),
        )
    )
