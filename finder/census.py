"""A census of the voids: the space in which they were looked for, their shapes, and their number at each redshift once every survey has the same galaxy density. Real surveys and mocks alike.

    python census.py real 0 <work> /data        -> /data/census/real/0000.npz       (sets and numbers as in job.py)
    cluster.py and results.py make the statistics out of these and the lists

Room: the volume where a void would count as clear of the edges (catalog.py), in steps of 0.05 in redshift, for three parts of the sky: 0 north galactic cap, 1 its part in DESI's northern imaging, 2 south.
Shape: how fast the smoothed density rises around the low point, along each axis: the slower, the longer the void. And the direction of the longest and the shortest axis to the line of sight.
Even: every sample thinned to EVEN galaxies per (Mpc/h)^3 and searched with one smoothing length, one spacing of that density. A void counts where at least 90% of a sphere of two spacings has been seen at
that density. Without this step a sparser survey would show fewer and larger voids at any redshift."""

import os
import sys
import shutil
import numpy as np
import healpy as hp
import numba as nb
from types import SimpleNamespace
from astropy.table import Table
import surveys
import voids
import catalog
import mocks
import job
from surveys import CAPS, pixel, dist, redshift, sky, xyz

EVEN = 1e-4
SPACE = EVEN ** (-1 / 3)
STEP = 0.3
ZBIN = np.arange(0, 1.1501, 0.05)
NPART = 3


def part(x):
    ra, dec, z = sky(x)
    return np.where(dec * 0 + (ra > 80) * (ra < 300) > 0, surveys.north(ra, dec) * 1, 2), z


def scatter(p, n, rng):
    """points spread evenly over a slice"""
    s = p.outline.sky
    ns = p.outline.nside
    q = hp.ring2nest(ns, rng.choice(np.flatnonzero(s), n))
    ra, dec = hp.pix2ang(ns * 64, q * 4096 + rng.integers(4096, size=n), nest=True, lonlat=True)
    return xyz(ra, dec, (p.d0**3 + rng.random(n) * (p.d1**3 - p.d0**3)) ** (1 / 3))


def volume(p):
    return p.outline.sky.mean() * 4 * np.pi * (p.d1**3 - p.d0**3) / 3


def tally(x, ok, v):
    a, z = part(x)
    return np.histogram2d(a[ok], z[ok], (np.arange(NPART + 1) - 0.5, ZBIN))[0] * v / len(x)


@nb.njit(cache=True, parallel=True)
def _tensor(c, g, wg, sg, r, wr, sr, lo, cs, m0, m1, m2, sig, cut):
    """curvature of ln(galaxies / expected) at each centre, as in voids._slide: value, slope (3), xx yy zz xy xz yz"""
    out = np.zeros((len(c), 10))
    for v in nb.prange(len(c)):
        G = np.zeros(10)
        Q = np.zeros(10)
        for k in range(3):
            voids._bell(c[v], g, wg, sg, lo, cs, m0, m1, m2, (1.0 + 0.5 * k) * cut * sig, sig * sig, G)
            voids._bell(c[v], r, wr, sr, lo, cs, m0, m1, m2, (1.0 + 0.5 * k) * cut * sig, sig * sig, Q)
            if G[0] > 1e-5 * Q[0]:
                break
        out[v] = G - Q
        out[v, 0] = np.log(max(G[0], 1e-30) / max(Q[0], 1e-30))
    return out


def shape(p, c, sig):
    """three curvatures (times sig^2, smallest first: that is the longest axis), the squared cosines of the longest and the shortest axis to the line of sight, and the curvature along the line of sight"""
    lo = np.minimum(p.r.min(0), c.min(0)) - 5 * sig
    m = np.ceil((np.maximum(p.r.max(0), c.max(0)) + 5 * sig - lo) / sig).astype(int)
    sg, og = voids._cells(p.g, lo, sig, *m)
    sr, o = voids._cells(p.r, lo, sig, *m)
    wr = p.wr * p.wg.sum() / p.wr.sum()
    t = _tensor(c, p.g[og], p.wg[og], sg, p.r[o], wr[o], sr, lo, sig, *m, sig, 4.0)
    H = np.empty((len(c), 3, 3))
    for a, b, k in ((0, 0, 4), (1, 1, 5), (2, 2, 6), (0, 1, 7), (0, 2, 8), (1, 2, 9)):
        H[:, a, b] = H[:, b, a] = t[:, k] * sig * sig
    e, ax = np.linalg.eigh(H)
    n = c / np.sqrt((c**2).sum(1))[:, None]
    mu = np.einsum('ij,ijk->ik', n, ax) ** 2
    return np.c_[e, mu[:, 0], mu[:, 2], np.einsum('ij,ijk,ik->i', n, H, n)].astype('f4')


def expected(name, cap, src, x):
    """galaxies per (Mpc/h)^3 that the survey should have at each place"""
    ra, dec, _ = sky(x)
    d = np.sqrt((x**2).sum(1))
    px = pixel(ra, dec)
    u = d / surveys.BIN - 0.5
    b = u.astype(int)
    u = u - b
    e = np.zeros(len(x))
    for k in surveys.SLICES[name][0]:
        with np.load(src + '/small/%s_%s.npz' % (k, cap)) as s:
            q = s['region'][px]
            N = s['dens']
            e += (
                s['place'][px]
                * ((1 - u) * N[q, b] + u * N[q, b + 1])
                * ((d > dist(surveys.REACH[k][0])) & (d < dist(surveys.REACH[k][1])))
            )
    return e


def even(name, cap, src, p, rng, draws):
    """voids at one common density. Where the survey is sparser than that, its galaxies weigh more, and the place doesn't count as seen"""
    p = surveys.load(name, cap, src, step=STEP * SPACE / p.spacing)
    ng, nr = expected(name, cap, src, p.g), expected(name, cap, src, p.r)
    a3 = (STEP * SPACE) ** 3
    kr, kg = nr > 0.3 * EVEN, ng > 0.3 * EVEN
    r, full = p.r[kr], np.minimum(1, nr[kr] / EVEN) * a3
    u = p.wg[kg] * EVEN / ng[kg]
    g = p.g[kg]
    ball = 4 / 3 * np.pi * (2 * SPACE) ** 3
    seen = lambda c: voids.profile(c, r, full, 2 * SPACE, 1)[:, 0] / ball
    y = scatter(p, 200000, rng)
    room = tally(y, p.outline.inside(y) & (seen(y) >= 0.9), volume(p))
    out = []
    for i in range(draws):
        k = rng.random(len(u)) < u
        q = SimpleNamespace(
            g=g[k],
            wg=np.maximum(1, u[k]),
            r=r,
            wr=np.full(len(r), a3 * EVEN),
            outline=p.outline,
            d0=p.d0,
            d1=p.d1,
        )
        v = catalog.ours(q, SPACE, SPACE)
        a, z = part(v['x'])
        out.append(np.c_[np.full(len(z), i), a, z, seen(v['x']), v['r_half'], v['r_core'], v['depth']])
    return room, np.concatenate(out).astype('f4')


def main(which, i, work, folder):
    f = folder + '/census/%s/%04d.npz' % (which, i)
    out = dict(np.load(f)) if os.path.exists(f) else {}
    names = [n for n in job.samples(which) if not any(k.startswith(n + '_') for k in out)]
    if not names:
        return
    os.makedirs(os.path.dirname(f), exist_ok=True)
    lists = folder + '/catalogs' if which == 'real' else folder + '/mocks/%s/%04d' % (which, i)
    src = folder
    if which != 'real':
        src = work + '/c_%s%04d' % (which, i)
        shutil.rmtree(src, ignore_errors=True)
        mocks.small(which, i, src, folder)
    for n in names:
        s = catalog.spacing(n, src)
        for m, cap in enumerate(CAPS):
            if not os.path.exists(lists + '/%s_%s_large.fits' % (n, cap)):
                continue
            p = surveys.load(n, cap, src)
            rng = np.random.default_rng([i, m, len(n)])
            y = scatter(p, 200000, rng)
            k = n + '_' + cap
            out[k + '_room'] = tally(y, p.outline.inside(y) & (p.outline.cover(y, 2 * s) >= 0.9), volume(p))
            out[k + '_volume'] = volume(p)
            for kind in ('large', 'small'):
                t = Table.read(lists + '/%s_%s.fits' % (k, kind))
                ok = np.asarray(t['clear'])
                c = np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1)[ok]
                out[k + '_%s_shape' % kind] = (
                    shape(p, c, float(t['sigma'][0])) if len(c) else np.zeros((0, 6), 'f4')
                )
            if n not in ('SDSS', 'BGS20'):
                out[k + '_even_room'], out[k + '_even'] = even(
                    n, cap, src, p, rng, 6 if which == 'real' else 1
                )
            print(
                which,
                i,
                k,
                'clear volume %.3f of %.3f (Gpc/h)^3' % (out[k + '_room'].sum() / 1e9, volume(p) / 1e9),
                'voids at one density',
                len(out.get(k + '_even', [])),
                flush=True,
            )
    if src != folder:
        shutil.rmtree(src, ignore_errors=True)
    np.savez(f + '.tmp.npz', **out)
    os.rename(f + '.tmp.npz', f)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
