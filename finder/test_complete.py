"""How many of the truly low places do the catalogs find, and how well do they place them? On the AbacusSummit mocks, against the matter.

    python test_complete.py 0-4 /data [slices]

The matter is smoothed over the same length as the galaxies, and every low point of it below the mean is a place that a perfect survey would list. It is moved to where the survey sees it (the mean motion of the matter
around it shifts its redshift), and it counts if it lies in the slice and clear of the edges. Found: one of our voids lies within one smoothing length. Low points are ranked by their depth.
The other way round: how many of our voids have a low point of the matter within one smoothing length, and how far away it is. Chance: the same for places shifted by 100 Mpc/h.
"""

import os
import sys
import numpy as np
from scipy.spatial import cKDTree
import scipy.fft as sf
import mocks
import surveys
import catalog
import voids
import truth
from truth import BOX, OUTPUTS, xyz


def lows(d, s):
    """the low points of the matter smoothed with a Gaussian of length s: places in the box, and the contrast there"""
    N = len(d)
    h = BOX / N
    k = [np.fft.fftfreq(N, h)] * 2 + [np.fft.rfftfreq(N, h)]
    F = sf.rfftn(d, workers=voids.NT)
    voids._mul(F, *[np.exp(-0.5 * (2 * np.pi * q * s) ** 2).astype('f4') for q in k])
    f = np.pad(sf.irfftn(F, s=d.shape, workers=voids.NT), 1, mode='wrap')
    q = np.stack(np.unravel_index(np.concatenate(voids._minima(f, 3)), f.shape), 1)
    c = f[tuple(q.T)]
    x = q.astype('f8')
    for a in range(3):
        e = np.eye(3, dtype=int)[a]
        l, r = f[tuple((q - e).T)], f[tuple((q + e).T)]
        x[:, a] += np.clip(0.5 * (l - r) / np.maximum(l + r - 2 * c, 1e-9), -0.5, 0.5)
    return (x - 0.5) * h % BOX, c


def images(y, far):
    """a place in the box as the observer in its middle sees it, with the box repeated"""
    s = np.arange(-1, 2) * BOX
    o = [y - 1000.0 + np.array([a, b, c]) for a in s for b in s for c in s]
    i = [np.flatnonzero((q**2).sum(1) < far**2) for q in o]
    return np.concatenate([q[j] for q, j in zip(o, i)]), np.concatenate(i)


if __name__ == '__main__':
    a, b = map(int, sys.argv[1].split('-'))
    folder = sys.argv[2]
    names = sys.argv[3:] or truth.SLICES
    S = {}
    for i in range(a, b + 1):
        work = '/dev/shm/complete%d' % i
        mocks.small('abacus', i, work, folder, {k for n in names for k in surveys.SLICES[n][0]})
        M = {}
        for n in names:
            o = int(np.max(truth.output(n, np.mean(surveys.SLICES[n][1:]))))
            if o not in M:
                M = {o: truth.Matter(folder, i, OUTPUTS[o])}
            s = catalog.spacing(n, work)
            for f, k in ((1.0, 'large'), (0.6, 'small')):
                y, c = lows(M[o].delta, f * s)
                rank = np.argsort(np.argsort(c)) / len(c)
                for cap in surveys.CAPS:
                    p = surveys.load(n, cap, work, 0.0, 0)
                    t = [t for m, d, q, t in truth.lists(folder, i, ('abacus',)) if (m, d, q) == (n, cap, k)]
                    if not t:
                        continue
                    v = xyz(t[0])
                    ok = np.asarray(t[0]['clear'])
                    x, j = images(y, p.d1 + 50.0)
                    u = x / np.sqrt((x**2).sum(1))[:, None]
                    x = x + sum(truth.at(M[o].v[q], y[j]) * u[:, q] for q in range(3))[:, None] * u
                    d = np.sqrt((x**2).sum(1))
                    q = (d > p.d0) & (d < p.d1)
                    x, j = x[q], j[q]
                    q = p.outline.inside(x)
                    x, j = x[q], j[q]
                    clear = p.outline.cover(x, 2 * s) >= 0.9
                    tv = cKDTree(v)
                    tx = cKDTree(x)
                    move = np.array([60.0, 60.0, 60.0])
                    S.setdefault((n, k), []).append(
                        (
                            rank[j][clear],
                            tv.query(x[clear])[0] / (f * s),
                            tv.query(x[clear] + move)[0] / (f * s),
                            tx.query(v[ok])[0] / (f * s),
                            tx.query(v[ok] + move)[0] / (f * s),
                            np.asarray(
                                t[0]['p_empty'] if 'p_empty' in t[0].colnames else np.full(len(v), np.nan)
                            )[ok],
                            np.full(ok.sum(), f * s),
                        )
                    )
        import shutil

        shutil.rmtree(work)
        print(i, 'done', flush=True)
    E = (0, 0.01, 0.05, 0.1, 0.25, 0.5, 1)
    for (n, k), q in S.items():
        r, d, dc, e, ec, pe, s = (np.concatenate(x) for x in zip(*q))
        near = e < 1
        hit = lambda q: '%.2f' % (d[q] < 1).mean() if q.sum() > 30 else '  - '
        print(
            '%-8s %-5s smoothed over %.1f Mpc/h: %6d low points of the matter, %6d voids | found, by depth of the matter, from the deepest: '
            % (n, k, s.mean(), len(r), len(e))
            + ' '.join(
                '%s%%-%s%%: %s' % ('%g' % (100 * u), '%g' % (100 * w), hit((r >= u) & (r < w)))
                for u, w in zip(E, E[1:])
            )
            + ' | by chance %.2f' % (dc < 1).mean()
        )
        print(
            '%16sour voids with a low point of the matter within one smoothing length: %.3f (by chance %.3f), within half: %.3f (%.3f); with a chance of being empty above .8: %.3f, below .4: %.3f | distance of these, median %.2f smoothing lengths = %.1f Mpc/h, 90%% within %.2f'
            % (
                '',
                near.mean(),
                (ec < 1).mean(),
                (e < 0.5).mean(),
                (ec < 0.5).mean(),
                near[pe > 0.8].mean() if (pe > 0.8).any() else np.nan,
                near[pe < 0.4].mean() if (pe < 0.4).any() else np.nan,
                np.median(e[near]),
                np.median((e * s)[near]),
                np.quantile(e[near], 0.9),
            ),
            flush=True,
        )
