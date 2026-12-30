"""Our voids in DESI's bright galaxies against DESIVAST, the void catalog that DESI has published for the same galaxies (arXiv:2411.00148): M_r below -20, z below 0.24.

    python desivast.py /data

DESIVAST has four lists: VoidFinder (spheres that hold no galaxy, joined to voids), and the watershed voids of V2 pruned as in VIDE, as in REVOLVER, or not at all (ZOBOV). It searches only the well-covered part of the sky (2,850
square degrees), so everything here is counted inside that part, at least 10 Mpc/h from its edges. By chance: the same numbers for random places.
"""

import sys
import numpy as np
import healpy as hp
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree
import surveys
from outline import Outline
from surveys import CAPS

NSIDE = 64


def pos(t):
    return np.stack([np.asarray(t[a], 'f8') for a in 'XYZ'], 1)


def ours(folder, k, c):
    t = Table.read(folder + '/catalogs/BGS20_%s_%s.fits' % (c, k))
    return np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1), t


def inside(x, holes, tree, r, biggest):
    """is a place inside one of the spheres?"""
    out = np.zeros(len(x), bool)
    for i, near in enumerate(tree.query_ball_point(x, biggest)):
        if near:
            d = np.sqrt(((holes[near] - x[i]) ** 2).sum(1))
            out[i] = (d < r[near]).any()
    return out


def mutual(a, b, reach):
    """share of a with a partner in b: each other's nearest, within reach"""
    d, j = cKDTree(b).query(a)
    i = cKDTree(a).query(b)[1]
    return (d < reach) & (i[j] == np.arange(len(a)))


def main(folder):
    raw = folder + '/raw/desivast/'
    S = {}
    add = lambda k, v, n=1: S.setdefault(k, []).append((v, n))
    rng = np.random.default_rng(5)
    for c in CAPS:
        g = fits.getdata(raw + 'V2_ZOBOV_%s.fits' % c, 'GALZONE')
        seen = np.zeros(12 * NSIDE**2, bool)
        x = pos(g)[g['OUT'] == 0]
        n = np.bincount(hp.vec2pix(NSIDE, *x.T), minlength=len(seen))
        seen = n > 0.3 * np.median(n[n > 0])
        O = Outline(hp.ud_grade(seen.astype(float), 256) > 0.5, surveys.dist(0.02), surveys.dist(0.24))
        deep = lambda x: O.inside(x) & (O.cover(x, 10.0) > 0.95)
        R = O.random(200000, 3) if hasattr(O, 'random') else None
        if R is None:
            u = rng.normal(size=(1500000, 3))
            u /= np.sqrt((u**2).sum(1))[:, None]
            R = u * (rng.random(len(u)) * (O.r1**3 - O.r0**3) + O.r0**3)[:, None] ** (1 / 3)
            R = R[O.inside(R)][:60000]
        R = R[deep(R)]
        f = fits.open(raw + 'VoidFinder_%s.fits' % c)
        holes, hr = pos(f['HOLES'].data), np.asarray(f['HOLES'].data['RADIUS'], 'f8')
        M = f['MAXIMALS'].data
        tree = cKDTree(holes)
        biggest = hr.max()
        inv = inside(R, holes, tree, hr, biggest)
        add('random in VoidFinder', inv.sum(), len(inv))
        G = pos(g)[g['OUT'] == 0]
        G = G[deep(G)]
        q = inside(G, holes, tree, hr, biggest)
        add('galaxies in VoidFinder', q.sum(), len(q))
        mx, mr = pos(M), np.asarray(M['RADIUS'], 'f8')
        k = deep(mx) & (M['EDGE'] == 0)
        mx, mr = mx[k], mr[k]
        add('VoidFinder voids', len(mx))
        for kind in ('large', 'small', 'vide'):
            x, t = ours(folder, kind, c)
            p = np.asarray(t['p_empty'], 'f8') if 'p_empty' in t.colnames else np.full(len(t), np.nan)
            k = deep(x) & np.asarray(t['clear'])
            x, p = x[k], p[k]
            r = np.asarray(t['r_vide' if kind == 'vide' else 'r_half'], 'f8')[k]
            q = inside(x, holes, tree, hr, biggest)
            add(kind + ' centres in VoidFinder', q.sum(), len(q))
            for a, b in ((0, 0.3), (0.3, 0.7), (0.7, 1.01)):
                j = (p >= a) & (p < b)
                add(
                    kind + ' centres in VoidFinder, chance %.1f to %.1f' % (a, min(b, 1)), q[j].sum(), j.sum()
                )
            for lo, hi in (
                (10, 13),
                (13, 16),
                (16, 99),
            ):  # is one of our centres inside the largest sphere of a VoidFinder void?
                j = (mr >= lo) & (mr < hi)
                d = cKDTree(x).query(mx[j])[0]
                e = cKDTree(x).query(R[:20000])[0]
                add(
                    'VoidFinder spheres of %d to %d with a %s centre inside' % (lo, hi, kind),
                    (d < mr[j]).sum(),
                    j.sum(),
                )
                (
                    add(
                        '   random places instead',
                        sum((e < v).mean() for v in mr[j]) if j.any() else 0,
                        j.sum(),
                    )
                    if False
                    else add(
                        'VoidFinder spheres of %d to %d with a %s centre inside, by chance' % (lo, hi, kind),
                        sum((e < v).mean() for v in mr[j]),
                        j.sum(),
                    )
                )
            for v2 in ('VIDE', 'REVOLVER'):
                V = fits.getdata(raw + 'V2_%s_%s.fits' % (v2, c), 'VOIDS')
                y = pos(V)
                s = np.asarray(V['RADIUS'], 'f8')
                j = deep(y) & (V['EDGE_AREA'] / V['TOT_AREA'] < 0.1)
                y, s = y[j], s[j]
                add('V2 %s voids' % v2, len(y)) if kind == 'large' else None
                add(
                    'V2 %s voids seen by %s within half their radius' % (v2, kind),
                    (cKDTree(x).query(y)[0] < 0.5 * s).sum(),
                    len(y),
                )
                e = cKDTree(x).query(R[:20000])[0]
                add(
                    'V2 %s voids seen by %s within half their radius, by chance' % (v2, kind),
                    sum((e < 0.5 * v).mean() for v in s),
                    len(s),
                )
                add(
                    '%s voids that are the nearest partner of a V2 %s void within 10 Mpc/h' % (kind, v2),
                    mutual(x, y, 10.0).sum(),
                    len(x),
                )
                w = rng.permutation(len(R))[: len(y)]
                add(
                    '%s voids that are the nearest partner of a V2 %s void within 10 Mpc/h, by chance'
                    % (kind, v2),
                    mutual(x, R[w], 10.0).sum(),
                    len(x),
                )
    for k, v in S.items():
        a, b = np.array(v, 'f8').sum(0)
        print(
            '%-95s %8.0f' % (k, a)
            if len(v[0]) and all(q[1] == 1 for q in v)
            else '%-95s %8.0f of %8.0f: %.3f' % (k, a, b, a / max(b, 1))
        )


if __name__ == '__main__':
    main(sys.argv[-1])
