"""The maps in which the voids are found: how strongly the galaxies cluster once smoothed, and how well the red and the emission-line galaxies agree. Real surveys against mocks.

    python fields.py real 0 <work> /data         -> /data/fields/real/0000.npz      (sets and numbers as in job.py)
    python fields.py show /data

At every place well inside the survey: the contrast of the galaxies, smoothed with a Gaussian of 10 or 19 Mpc/h, on a grid of 5. Kept for each cap and each third in redshift: its mean, its variance, the part
of that which is noise, its distribution, and for red and emission-line galaxies at z = 0.8 to 1.1 the product of both contrasts. They share no galaxy, so the product holds no noise. Also the
correlation function of the galaxies out to 150 Mpc/h."""

import os
import sys
import glob
import shutil
import numpy as np
import numba as nb
import scipy.fft as sf
import surveys
import voids
import mocks
import job
from surveys import CAPS

H, SIG, RMAX, DR = 5.0, (10.0, 19.0), 150.0, 5.0
EDGES = np.r_[np.linspace(-1, 2, 61), 99.0]
WHOLE = 0.95
surveys.SLICES.update({'LRG3': (['LRG'], 0.8, 1.1), 'ELG3': (['ELG'], 0.8, 1.1)})


def grid(ps):
    lo = np.min([p.r.min(0) for p in ps], 0) - 60
    hi = np.max([p.r.max(0) for p in ps], 0) + 60
    return lo, [sf.next_fast_len(int(np.ceil((b - a) / H)) + 1, real=True) for a, b in zip(lo, hi)]


def bell(F, n, s):
    k = [np.fft.fftfreq(n[0], H), np.fft.fftfreq(n[1], H), np.fft.rfftfreq(n[2], H)]
    F = F.copy()
    voids._mul(
        F, *[np.exp(-0.5 * (2 * np.pi * q * np.sqrt(max(s * s - H * H / 6, 0))) ** 2).astype('f4') for q in k]
    )
    return sf.irfftn(F, s=n, workers=voids.NT, overwrite_x=True)


@nb.njit(cache=True)
def _thirds(lo, n0, n1, n2, h, e):
    """in which third of the slice each cell lies; 9 outside of it"""
    t = np.full((n0, n1, n2), 9, np.uint8)
    for i in range(n0):
        for j in range(n1):
            s = (lo[0] + (i + 0.5) * h) ** 2 + (lo[1] + (j + 0.5) * h) ** 2
            for k in range(n2):
                d = np.sqrt(s + (lo[2] + (k + 0.5) * h) ** 2)
                for q in range(3):
                    if d >= e[q] and d < e[q + 1]:
                        t[i, j, k] = q
    return t


@nb.njit(cache=True)
def _rings(C, W, n0, n1, n2, h, nr, dr):
    """sums over separation of two correlations that the Fourier transform gave"""
    a = np.zeros(nr)
    b = np.zeros(nr)
    m = int(np.ceil(nr * dr / h))
    for i in range(-m, m + 1):
        for j in range(-m, m + 1):
            for k in range(0, m + 1):
                r = h * np.sqrt(i * i + j * j + k * k)
                q = int(r / dr)
                if q < nr and (i or j or k):
                    w = 1.0 if k == 0 else 2.0
                    a[q] += w * C[i % n0, j % n1, k]
                    b[q] += w * W[i % n0, j % n1, k]
    return a, b


class Map:
    """the galaxies of one sample on the grid, in Fourier space"""

    def __init__(s, p, lo, n):
        ft = lambda x, w: sf.rfftn(voids.deposit(x, np.asarray(w, 'f8'), *n, lo, H), workers=voids.NT)
        s.n = n
        s.D, s.S, s.R, s.O = (
            ft(p.g, p.wg),
            ft(p.g, p.wg**2),
            ft(p.r, p.wr),
            ft(p.r, np.full(len(p.r), (0.3 * p.spacing / H) ** 3)),
        )
        s.p = p

    def whole(s, sig):
        return bell(s.O, s.n, sig) > WHOLE  # where nearly all of the bell lies inside the survey

    def smooth(s, sig, ok):
        """the contrast in these cells, and the noise in its square"""
        R = bell(s.R, s.n, sig)[ok].astype('f8')
        d = bell(s.D, s.n, sig)[ok] / R - 1
        return d, bell(s.S, s.n, sig / np.sqrt(2))[ok] * H**3 * (4 * np.pi * sig**2) ** -1.5 / R**2

    def pairs(s, o):
        """correlation function with the sample o"""
        a = np.conj(s.D - s.R) * (o.D - o.R)
        b = np.conj(s.R) * o.R
        return _rings(*(sf.irfftn(q, s=s.n, workers=voids.NT) for q in (a, b)), *s.n, H, int(RMAX / DR), DR)


def numbers(M, third, tag, out):
    """M: one map, or two on the same grid"""
    for sig in SIG:
        ok = third < 3
        for m in M:
            ok &= m.whole(sig)
        t = third[ok]
        c = lambda w=None: np.bincount(t, w, 3)
        d, v = zip(*[m.smooth(sig, ok) for m in M])
        k = tag + '_%d_' % sig
        out[k + 'cells'] = c()
        for j in range(len(M)):
            q = str(j) if len(M) > 1 else ''
            out[k + 'mean' + q] = c(d[j])
            out[k + 'square' + q] = c(d[j] ** 2)
            out[k + 'cube' + q] = c(d[j] ** 3)
            out[k + 'noise' + q] = c(v[j])
            out[k + 'spread' + q] = np.histogram(d[j], EDGES)[0]
        if len(M) > 1:
            out[k + 'product'] = c(d[0] * d[1])
            e0, e1 = (np.quantile(x[::7], np.linspace(0, 1, 11)[1:-1]) for x in d)
            a, b = np.digitize(d[0], e0), np.digitize(d[1], e1)
            out[k + 'other1'] = np.bincount(a, d[1], 10) / np.bincount(a, minlength=10)
            out[k + 'other0'] = np.bincount(b, d[0], 10) / np.bincount(b, minlength=10)
            out[k + 'own0'] = np.bincount(a, d[0], 10) / np.bincount(a, minlength=10)
            out[k + 'own1'] = np.bincount(b, d[1], 10) / np.bincount(b, minlength=10)
            out[k + 'both'] = np.histogram2d(d[0], d[1], (EDGES[::3], EDGES[::3]))[0]
    for i in range(len(M)):
        for j in range(i, len(M)):
            out[tag + '_pairs%d%d' % (i, j)], out[tag + '_expected%d%d' % (i, j)] = M[i].pairs(M[j])


def main(which, i, work, folder):
    f = folder + '/fields/%s/%04d.npz' % (which, i)
    out = dict(np.load(f)) if os.path.exists(f) else {}
    names = [
        n
        for n in job.samples(which)
        if n in os.environ.get('ONLY', n).split(',') and not any(k.startswith(n + '_') for k in out)
    ]
    src = folder
    if not names:
        return
    os.makedirs(os.path.dirname(f), exist_ok=True)
    if which != 'real':
        src = work + '/f_%s%04d' % (which, i)
        shutil.rmtree(src, ignore_errors=True)
        mocks.small(which, i, src, folder, {k for n in names for k in surveys.SLICES[n][0]})
    for cap in CAPS:
        for n in names + (['pair'] if 'LRG+ELG' in names else []):
            if n == 'SDSS' and cap == 'SGC':
                continue
            P = [surveys.load(k, cap, src) for k in (('LRG3', 'ELG3') if n == 'pair' else (n,))]
            lo, m = grid(P)
            M = [Map(p, lo, m) for p in P]
            numbers(M, _thirds(lo, *m, H, surveys.dist(np.linspace(P[0].z0, P[0].z1, 4))), n + '_' + cap, out)
            print(which, i, n, cap, m, flush=True)
            del M, P
    if src != folder:
        shutil.rmtree(src, ignore_errors=True)
    np.savez(f + '.tmp.npz', **out)
    os.rename(f + '.tmp.npz', f)


def both(q, k):
    return sum(q[k % c] for c in CAPS if k % c in q)


def show(folder):
    rd = lambda w: [
        dict(np.load(f)) for f in sorted(glob.glob(folder + '/fields/%s/0*.npz' % w)) if '.tmp' not in f
    ]
    real = rd('real')[0]
    S = {w: rd(w) for w in ('abacus', 'ez', 'patchy', 'thin')}

    def var(q, n, s, j=''):
        g = lambda k: both(q, n + '_%s_' + '%d_' % s + k + ('' if k == 'cells' else j))
        c = g('cells')
        return np.r_[
            g('square').sum() / c.sum() - (g('mean').sum() / c.sum()) ** 2 - g('noise').sum() / c.sum(),
            g('square') / c - (g('mean') / c) ** 2 - g('noise') / c,
        ]

    def cross(q, s):
        g = lambda k: both(q, 'pair_%s_' + '%d_' % s + k)
        c = g('cells')
        return np.r_[
            g('product').sum() / c.sum() - g('mean0').sum() * g('mean1').sum() / c.sum() ** 2,
            g('product') / c - g('mean0') * g('mean1') / c**2,
        ]

    def noise(q, n, s, j=''):
        g = lambda k: both(q, n + '_%s_' + '%d_' % s + k + ('' if k == 'cells' else j))
        return np.r_[g('noise').sum() / g('cells').sum(), g('noise') / g('cells')]

    def line(tag, f):
        a = f(real)
        t = '%-46s real %s' % (tag, ' '.join('%.4f' % x for x in a))
        for w, m in S.items():
            try:
                b = np.array([f(q) for q in m])
            except (KeyError, ZeroDivisionError, TypeError, AttributeError):
                continue
            if len(b) > 1 and np.isfinite(b).all():
                t += ' | %s (%d) real over mocks %s' % (
                    w,
                    len(b),
                    ' '.join('%.3f+-%.3f' % x for x in zip(a / b.mean(0), b.std(0, ddof=1) / b.mean(0))),
                )
        print(t)

    print('All, then each third in redshift. Clustering: variance of the smoothed map without its noise')
    for s in SIG:
        for n in job.SETS['real']:
            line('%s, clustering at %d Mpc/h' % (n, s), lambda q: var(q, n, s))
            line('%s, noise at %d' % (n, s), lambda q: noise(q, n, s))
        for j, n in enumerate(('red', 'emission-line')):
            line('%s .8 to 1.1, clustering at %d' % (n, s), lambda q: var(q, 'pair', s, str(j)))
            line('%s, noise at %d' % (n, s), lambda q: noise(q, 'pair', s, str(j)))
        line('red times emission-line at %d' % s, lambda q: cross(q, s))
        line(
            'agreement (correlation) at %d' % s,
            lambda q: cross(q, s) / np.sqrt(var(q, 'pair', s, '0') * var(q, 'pair', s, '1')),
        )
    r = np.arange(RMAX / DR) * DR + DR / 2
    for n in list(job.SETS['real']) + ['pair']:
        for ij in ('00', '01', '11') if n == 'pair' else ('00',):
            f = lambda q: (both(q, n + '_%s_pairs' + ij) / both(q, n + '_%s_expected' + ij))[2:16:2]
            line('%s %s correlation function, r %s' % (n, ij, ' '.join('%d' % x for x in r[2:16:2])), f)


if __name__ == '__main__':
    if sys.argv[1] == 'show':
        show(sys.argv[2])
    else:
        main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
