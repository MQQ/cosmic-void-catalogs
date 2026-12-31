"""A second void finder, written from the description in the paper alone, against voids.py. It is simple and slow: two plain Gaussian sums over the galaxies and over the random points, out to seven smoothing lengths, a grid of a fifth of
a smoothing length to start from, and SciPy's minimizer. It shares no routine with voids.py. Written on 31 December 2026, after the real surveys had been read. It changed nothing in the catalogs.

    python test_plain.py find /data SDSS NGC       the whole search again: which voids do both finders have?  (a minute to half an hour with 32 cores)
    python test_plain.py keep /data [SDSS ...]     voids.py ends its Gaussian smoothly at four smoothing lengths. Every void of the finished lists slides on to the low point of the plain Gaussian. How many different ones are left?
"""

import os
import sys
import time
import numpy as np
import numba as nb
import scipy.fft as sf
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from concurrent.futures import ThreadPoolExecutor
import surveys
import catalog

NT = int(os.environ.get('NUMBA_NUM_THREADS', 8))
CUT = 7.0


@nb.njit(cache=True)
def cells(x, lo, c, m):
    """the points in the order of cells of size c, and where each cell starts"""
    k = np.empty(len(x), np.int64)
    for q in range(len(x)):
        k[q] = (int((x[q, 0] - lo[0]) / c) * m[1] + int((x[q, 1] - lo[1]) / c)) * m[2] + int(
            (x[q, 2] - lo[2]) / c
        )
    o = np.argsort(k)
    st = np.zeros(m[0] * m[1] * m[2] + 1, np.int64)
    for q in k:
        st[q + 1] += 1
    return np.cumsum(st), o


@nb.njit(cache=True, nogil=True)
def sums(p, x, w, st, lo, c, m, s, cut):
    """the plain Gaussian sum at p, its slope and its curvature"""
    S = 0.0
    g = np.zeros(3)
    H = np.zeros((3, 3))
    R2 = (cut * s) ** 2
    n = int(np.ceil(cut * s / c))
    a = [int((p[i] - lo[i]) / c) for i in range(3)]
    e = np.zeros(3)
    for i in range(max(a[0] - n, 0), min(a[0] + n + 1, m[0])):
        for j in range(max(a[1] - n, 0), min(a[1] + n + 1, m[1])):
            u, v = max(a[2] - n, 0), min(a[2] + n + 1, m[2])
            if v <= u:
                continue
            b = (i * m[1] + j) * m[2]
            for q in range(st[b + u], st[b + v]):
                e[0] = x[q, 0] - p[0]
                e[1] = x[q, 1] - p[1]
                e[2] = x[q, 2] - p[2]
                r2 = e[0] ** 2 + e[1] ** 2 + e[2] ** 2
                if r2 >= R2:
                    continue
                k = w[q] * np.exp(-r2 / (2 * s * s))
                S += k
                for y in range(3):
                    g[y] += k * e[y] / s**2
                    for z in range(3):
                        H[y, z] += k * (e[y] * e[z] / s**4 - (1.0 / s**2 if y == z else 0.0))
    return S, g, H


@nb.njit(cache=True, nogil=True)
def value(p, G, R, lo, c, m, s, cut):
    """logarithm of galaxies over expected galaxies, slope and curvature"""
    A, a, AA = sums(p, G[0], G[1], G[2], lo, c, m, s, cut)
    B, b, BB = sums(p, R[0], R[1], R[2], lo, c, m, s, cut)
    if A <= 0 or B <= 0:
        return 99.0, a, AA
    a = a / A
    b = b / B
    return np.log(A / B), a - b, (AA / A - np.outer(a, a)) - (BB / B - np.outer(b, b))


@nb.njit(cache=True, parallel=True)
def slide(X, G, R, lo, c, m, s, cut):
    """downhill from every point, with Newton's steps of a quarter smoothing length at most. Returns the places, the values, and whether it is a low point"""
    Y = X.copy()
    F = np.full(len(X), 99.0)
    ok = np.zeros(len(X), np.bool_)
    for i in nb.prange(len(X)):
        x = X[i].copy()
        f, g, H = value(x, G, R, lo, c, m, s, cut)
        if f == 99.0:
            continue
        for it in range(400):
            w, u = np.linalg.eigh(H)
            d = np.zeros(3)
            for q in range(3):
                d -= u[:, q].copy() * (u[:, q].copy() @ g) / max(abs(w[q]), 1e-4 / s**2)
            l = np.sqrt((d**2).sum())
            d *= min(1.0, 0.25 * s / max(l, 1e-99))
            k = 1.0
            while k > 1e-7:
                f2, g2, H2 = value(x + k * d, G, R, lo, c, m, s, cut)
                if f2 <= f + 1e-13:
                    break
                k *= 0.5
            else:
                break
            x = x + k * d
            f, g, H = f2, g2, H2
            if l < 1e-6 * s:
                break
        Y[i] = x
        F[i] = f
        ok[i] = f < 0 and np.abs(g).max() * s < 1e-5 and np.linalg.eigvalsh(H)[0] > 0
    return Y, F, ok


class Field:
    """the ratio of the two sums for a survey p, smoothed over s"""

    def __init__(f, p, s):
        f.s = s
        f.lo = np.minimum(p.g.min(0), p.r.min(0)) - 10 * s
        hi = np.maximum(p.g.max(0), p.r.max(0)) + 10 * s
        f.m = np.ceil((hi - f.lo) / s).astype(np.int64)
        wr = p.wr * p.wg.sum() / p.wr.sum()
        a, o = cells(p.g, f.lo, s, f.m)
        f.G = (p.g[o].astype('f8'), p.wg[o].astype('f8'), a)
        a, o = cells(p.r, f.lo, s, f.m)
        f.R = (p.r[o].astype('f8'), wr[o].astype('f8'), a)

    def __call__(f, y):
        return value(y, f.G, f.R, f.lo, f.s, f.m, f.s, CUT)

    def slide(f, X):
        return slide(X, f.G, f.R, f.lo, f.s, f.m, f.s, CUT)


def grid(p, s, h):
    """both sums on a grid of step h, by Fourier transforms"""
    lo = p.r.min(0) - 6 * s
    n = [sf.next_fast_len(int(np.ceil(q / h)) + 1, real=True) for q in p.r.max(0) + 6 * s - lo]
    k = [np.fft.fftfreq(n[0], h), np.fft.fftfreq(n[1], h), np.fft.rfftfreq(n[2], h)]
    wr = p.wr * p.wg.sum() / p.wr.sum()
    F = []
    for x, w in ((p.g, p.wg), (p.r, wr)):
        i = np.floor((x - lo) / h).astype(np.int64)
        a = np.bincount((i[:, 0] * n[1] + i[:, 1]) * n[2] + i[:, 2], w, n[0] * n[1] * n[2]).reshape(n)
        c = np.sqrt(s * s - h * h / 12)
        A = sf.rfftn(a, workers=NT)
        del a  # the cell adds h^2 / 12 to the width
        for ax, q in enumerate(k):
            A *= np.exp(-0.5 * (2 * np.pi * q * c) ** 2).reshape([-1 if j == ax else 1 for j in range(3)])
        F.append(sf.irfftn(A, s=n, workers=NT))
        del A
    return F[0], F[1], lo, n


@nb.njit(parallel=True, cache=True)
def lows(D, R, floor, top):
    """cells below all 26 neighbours"""
    n0, n1, n2 = D.shape
    f = np.full(D.shape, 9.0)
    c = np.zeros(D.shape, np.bool_)
    for i in nb.prange(n0):
        for j in range(n1):
            for k in range(n2):
                if R[i, j, k] > floor:
                    f[i, j, k] = D[i, j, k] / R[i, j, k] - 1
    for i in nb.prange(1, n0 - 1):
        for j in range(1, n1 - 1):
            for k in range(1, n2 - 1):
                if f[i, j, k] >= top:
                    continue
                low = True
                for a in range(-1, 2):
                    for b in range(-1, 2):
                        for d in range(-1, 2):
                            if f[i + a, j + b, k + d] < f[i, j, k]:
                                low = False
                c[i, j, k] = low
    return c


def search(p, s):
    """all low points below the mean, inside the survey, with more than half of the Gaussian inside too"""
    h = 0.2 * s
    D, R, lo, n = grid(p, s, h)
    start = (np.argwhere(lows(D, R, 0.05 * p.wg.sum() / p.outline.volume() * h**3, 0.05)) + 0.5) * h + lo
    start = start[p.outline.window(start, s) > 0.25]
    F = Field(p, s)

    def down(x0):
        m = {}

        def f(y):
            k = y.tobytes()
            if k not in m:
                m[k] = F(x0 + s * y)
            return m[k]

        try:
            r = minimize(
                lambda y: f(y)[0],
                np.zeros(3),
                jac=lambda y: f(y)[1] * s,
                hess=lambda y: f(y)[2] * s * s,
                method='trust-exact',
                options=dict(initial_trust_radius=0.2, max_trust_radius=0.5, gtol=1e-7, maxiter=300),
            )
        except Exception:
            return x0, 99.0, False
        v = f(r.x)
        return (
            x0 + s * r.x,
            v[0],
            v[0] < 0 and np.linalg.eigvalsh(v[2])[0] > 0 and np.abs(v[1] * s).max() < 1e-4,
        )

    with ThreadPoolExecutor(NT) as ex:
        Q = list(ex.map(down, start))
    x, f, ok = (np.array([q[i] for q in Q]) for i in range(3))
    i = np.flatnonzero(ok)
    i = i[p.outline.inside(x[i])]
    i = i[p.outline.window(x[i], s) > 0.5]
    i = i[np.argsort(f[i], kind='stable')]
    T = cKDTree(x[i])
    gone = np.zeros(len(i), bool)
    keep = []
    for a in range(len(i)):
        if not gone[a]:
            keep.append(i[a])
            gone[T.query_ball_point(x[i[a]], 0.05 * s)] = True
    return x[keep], np.exp(f[keep]) - 1


def find(folder, name, cap):
    import voids

    p = surveys.load(name, cap, folder)
    l = catalog.spacing(name, folder)
    good = lambda z: (p.outline.cover(z, 2 * l) >= 0.9) & (lambda d: (d >= p.d0) & (d < p.d1))(
        np.sqrt((z**2).sum(1))
    )
    for kind, s in (('large', l), ('small', 0.6 * l)):
        t = time.time()
        x, d = search(p, s)
        t = time.time() - t
        v = voids.Sample(p.g, p.r, p.wg, p.wr, p.outline).find(sigma=s)
        y = v['pos']
        a, i = cKDTree(y).query(x)
        b = cKDTree(x).query(y)[0]
        m, q = a < 0.3 * s, b < 0.3 * s
        cx, cy = good(x), good(y)
        print(
            '%-7s %s %s: this finder %d voids (%.0f s), voids.py %d. Of this finder\'s, voids.py has %.4f (clear of the edges: %d, %.4f). Of those of voids.py, this one has %.4f (%d, %.4f). Same void: %.4f smoothing lengths apart (median), depth %+.4f (mean, voids.py less this one)'
            % (
                name,
                cap,
                kind,
                len(x),
                t,
                len(y),
                m.mean(),
                cx.sum(),
                m[cx].mean(),
                q.mean(),
                cy.sum(),
                q[cy].mean(),
                np.median(a[m]) / s,
                (v['depth'][i[m]] - d[m]).mean(),
            ),
            flush=True,
        )


def keep(folder, names):
    from astropy.table import Table

    total = {k: np.zeros(4, int) for k in ('large', 'small')}
    for n in names:
        for kind in ('large', 'small'):
            q = np.zeros(4, int)
            for c in surveys.CAPS:
                t = Table.read('%s/catalogs/%s_%s_%s.fits' % (folder, n, c, kind))
                X = np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1)
                clear = np.asarray(t['clear'], bool)
                if not len(X):
                    continue
                s = catalog.spacing(n, folder) * (1.0 if kind == 'large' else 0.6)
                Y, f, ok = Field(surveys.load(n, c, folder), s).slide(X)

                def different(i):
                    e = cKDTree(Y[i]).query_pairs(0.02 * s, output_type='ndarray')
                    return (
                        connected_components(
                            coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(i), len(i))), False
                        )[0]
                        if len(i)
                        else 0
                    )

                q += len(X), different(np.flatnonzero(ok)), clear.sum(), different(np.flatnonzero(ok & clear))
            total[kind] += q
            print(
                '%-7s %s: %6d voids, %.4f of them with a low point of their own | clear of the edges %6d, %.4f'
                % (n, kind, q[0], q[1] / q[0], q[2], q[3] / q[2]),
                flush=True,
            )
    for kind, q in total.items():
        print(
            'all     %s: %6d voids, %.4f of them with a low point of their own | clear of the edges %6d, %.4f'
            % (kind, q[0], q[1] / q[0], q[2], q[3] / q[2])
        )


if __name__ == '__main__':
    (
        find(*sys.argv[2:5])
        if sys.argv[1] == 'find'
        else keep(sys.argv[2], sys.argv[3:] or list(surveys.SLICES)[:8])
    )
