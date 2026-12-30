"""What does DR1's patchy sky do to the voids? The same simulated galaxies seen through three skies: the same area without any gaps ("no gaps"), DR1's tiles with
one completeness everywhere ("gaps only"), and DR1 as it is ("DR1"). patchy.py <sample> <seed> ...   Finder and smoothing length are the same for all three.
found: the share of voids that also exist, within 15 Mpc/h, in the sky without gaps. empty: matter within 20 Mpc/h of the centre is among the emptiest tenth of all places.
"""

import sys
import time
import numpy as np
import healpy as hp
from where import *
import lib
import mocks
import fastvoid as fv
from mocks import M, NS, L, dist, red, sky, DESI, DONE, LEFT, FILE
from sparse import at, matter
from scipy.spatial import cKDTree
from scipy.interpolate import interp1d

C = np.array(hp.pix2vec(NS, np.arange(hp.nside2npix(NS)))).T


def near(a, b, deg):
    return np.isfinite(cKDTree(b).query(a, distance_upper_bound=2 * np.sin(np.radians(deg) / 2))[0])


def fill(m, out=10.0, back=6.0):
    """the footprint with its gaps closed, and 4 degrees wider, so that its own edge stays away from DR1's tiles"""
    big = near(C, C[m], out)
    return big & ~near(C, C[~big], back)


def skies(name, cap, uni, nr=20):
    """galaxies and random points for the sky without gaps and for DR1, with one set of random numbers"""
    kind, z0, z1, parts = mocks.SAMPLES[name]
    n = M['bright' if kind == 'BGS' else 'dark'].astype(int) * (M['NGC'] if cap == 'NGC' else ~M['NGC'])
    r0, r1 = float(dist(z0)), float(dist(z1))
    F = fill(n > 0)
    v = C[F]
    out = [[], [], [], []]
    lo, hi = np.minimum(v.min(0) * r1, v.min(0) * r0) - 5, np.maximum(v.max(0) * r1, v.max(0) * r0) + 5
    for i, (k, files) in enumerate(parts):
        t = np.loadtxt(DESI + '%s_%s_nz.txt' % (FILE[k], cap))
        f = interp1d(np.r_[0, t[:, 0], 5], np.r_[t[0, 3], t[:, 3], 0], bounds_error=False, fill_value=0)
        c = np.array(DONE[k])[np.minimum(n, 7)] * LEFT[k]
        mean = c[n > 0].mean()
        dens = 3.6e-4 * len(files)
        rng = np.random.default_rng(10 + i)
        X = np.concatenate([lib.galaxies(q.replace('E102', uni), 2, 1.0)[0] for q in files])

        def cut(x):
            q, r = sky(x)
            k = (r > r0) & (r < r1)
            x, q, r = x[k], q[k], r[k]
            k = F[q]
            x, q, r = x[k], q[k], r[k]
            p = f(red(r)) / dens
            u = rng.random(len(x))
            return x[u < mean * p], x[(u < c[q] * p) & (n[q] > 0)]

        for o in (
            np.stack(
                np.meshgrid(
                    *[np.arange(np.floor(a / L), np.floor(b / L) + 1) for a, b in zip(lo, hi)], indexing='ij'
                ),
                -1,
            ).reshape(-1, 3)
            * L
        ):
            if np.sqrt((np.maximum(np.maximum(o, -(o + L)), 0) ** 2).sum()) > r1:
                continue
            a, b = cut(X + o)
            out[0].append(a)
            out[2].append(b)
            for _ in range(nr // 10):
                a, b = cut(rng.random((int(dens * 10 * L**3), 3)) * L + o)
                out[1].append(a)
                out[3].append(b)
    return [np.concatenate(q) for q in out], F, n, r0, r1


if __name__ == '__main__':
    name = sys.argv[1]
    z = 'z95' if name in ('LRG3', 'LRG+ELG') else 'z50'
    rows = {}
    for s in sys.argv[2:]:
        T, q10 = matter(UNI + 'E' + s + z)
        for cap in ('NGC', 'SGC'):
            t0 = time.time()
            (g0, x0, g1, x1), F, n, r0, r1 = skies(name, cap, 'E' + s)
            tile = n > 0
            vol = tile.mean() * 4 * np.pi * (r1**3 - r0**3) / 3
            mps = (vol / len(g1)) ** (1 / 3)
            on = lambda x: tile[sky(x)[0]]
            W = {'no gaps': (g0, x0, F), 'gaps only': (g0[on(g0)], x0[on(x0)], tile), 'DR1': (g1, x1, tile)}
            for sm in (1.0, 0.6):
                V = {}
                for w, (g, x, m) in W.items():
                    R = fv.Region(g, x)
                    R.mps = mps
                    a = R.find(sm)
                    c = a['pos']
                    o = np.argsort(-a['r_core'])
                    V[w] = dict(
                        p=c[o],
                        r=a['r_core'][o],
                        clear=mocks.cover(c[o], 30.0, m, r0, r1) > 0.95,
                        e=at(T, c[o]) < q10,
                        on=on(c[o]),
                        seen=0,
                    )
                base = cKDTree(V['no gaps']['p'])
                for w, q in V.items():
                    d, j = base.query(q['p'], distance_upper_bound=15.0)
                    hit = np.isfinite(d)
                    size = np.full(len(d), np.nan)
                    size[hit] = q['r'][hit] / V['no gaps']['r'][j[hit]]
                    back = np.isfinite(cKDTree(q['p']).query(V['no gaps']['p'], distance_upper_bound=15.0)[0])
                    ck = np.isfinite(
                        cKDTree(q['p'][q['clear']]).query(V['no gaps']['p'], distance_upper_bound=15.0)[0]
                    )
                    b = V['no gaps']
                    top = np.arange(len(b['p'])) < len(b['p']) // 4
                    rows.setdefault((sm, w), []).append(
                        dict(
                            n=q['on'].sum(),
                            clear=(q['clear'] & q['on']).sum(),
                            hc=hit[q['clear'] & q['on']],
                            hn=hit[~q['clear'] & q['on']],
                            ec=q['e'][q['clear'] & q['on']],
                            en=q['e'][~q['clear'] & q['on']],
                            sc=size[q['clear'] & q['on']],
                            sn=size[~q['clear'] & q['on']],
                            back=back[b['on']],
                            backtop=back[b['on'] & top],
                            ck=ck[b['on']],
                            cktop=ck[b['on'] & top],
                        )
                    )
            print(
                'universe %s %s: %d and %d galaxies, area without gaps %.0f, tiles %.0f deg^2, spacing %.1f, %.0f s'
                % (s, cap, len(g0), len(g1), F.mean() * 41253, tile.mean() * 41253, mps, time.time() - t0),
                flush=True,
            )
    k = lambda v, q: np.concatenate([a[q] for a in v])
    print(
        '%s, only voids on the tiles. Voids per universe | clear of an edge: share, found, truly empty, size | near an edge: found, truly empty, size | voids of the sky without gaps that are found: all, clear ones only, largest quarter, clear ones only'
        % name
    )
    for (sm, w), v in rows.items():
        N, c = sum(a['n'] for a in v), sum(a['clear'] for a in v)
        u = len(sys.argv[2:])
        print(
            '%-6s %-10s %6.0f | %.2f %.2f %.2f %.2f | %.2f %.2f %.2f | %.2f %.2f %.2f %.2f'
            % (
                'large' if sm == 1 else 'small',
                w,
                N / u,
                c / N,
                k(v, 'hc').mean(),
                k(v, 'ec').mean(),
                np.nanmedian(k(v, 'sc')),
                k(v, 'hn').mean(),
                k(v, 'en').mean(),
                np.nanmedian(k(v, 'sn')),
                k(v, 'back').mean(),
                k(v, 'ck').mean(),
                k(v, 'backtop').mean(),
                k(v, 'cktop').mean(),
            ),
            flush=True,
        )
