"""The void finder of this project. A void is a low point of the galaxy density, smoothed with a Gaussian and divided by the random points smoothed the same way.
The method is the grid method of REVOLVER (Nadathur et al. 2019, arXiv:1904.01030, https://github.com/seshnadathur/Revolver), with five changes that the paper explains. The program is written from scratch.

    from voids import Sample
    v = Sample(gal, ran, w_gal, w_ran).find(1.)        # large voids: smoothed over one mean galaxy spacing
    v = Sample(gal, ran, w_gal, w_ran).find(.6)        # small voids: 0.6 of a spacing
    v = Sample(gal, ran, w_gal, w_ran).find(sigma=16)  # one fixed length in Mpc/h, to compare surveys

Positions are Cartesian, in Mpc/h. The grid only suggests where to look: each centre then slides to the true low point, summed directly over the galaxies and random
points. So the centres don't depend on the grid. The grid also measures how large the valley around each low point is.
Threads: NT, or half the cores."""

import os
import time
import numpy as np
import numba as nb
import scipy.fft as sf
from scipy.spatial import cKDTree

NT = int(os.environ.get('NT', max(1, (os.cpu_count() or 2) // 2)))
nb.set_num_threads(min(NT, nb.config.NUMBA_NUM_THREADS))

# ---------------------------------------------------------------- the grid


@nb.njit(cache=True, nogil=True)
def deposit(x, w, n0, n1, n2, lo, h):
    """cloud-in-cell"""
    d = np.zeros((n0, n1, n2), np.float32)
    for q in range(len(x)):
        X = (x[q, 0] - lo[0]) / h - 0.5
        Y = (x[q, 1] - lo[1]) / h - 0.5
        Z = (x[q, 2] - lo[2]) / h - 0.5
        i = int(np.floor(X))
        j = int(np.floor(Y))
        k = int(np.floor(Z))
        a = X - i
        b = Y - j
        c = Z - k
        if i < 0 or j < 0 or k < 0 or i + 1 >= n0 or j + 1 >= n1 or k + 1 >= n2:
            continue
        u = w[q]
        d[i, j, k] += u * (1 - a) * (1 - b) * (1 - c)
        d[i, j, k + 1] += u * (1 - a) * (1 - b) * c
        d[i, j + 1, k] += u * (1 - a) * b * (1 - c)
        d[i, j + 1, k + 1] += u * (1 - a) * b * c
        d[i + 1, j, k] += u * a * (1 - b) * (1 - c)
        d[i + 1, j, k + 1] += u * a * (1 - b) * c
        d[i + 1, j + 1, k] += u * a * b * (1 - c)
        d[i + 1, j + 1, k + 1] += u * a * b * c
    return d


@nb.njit(cache=True, parallel=True)
def _mul(F, gx, gy, gz):
    for i in nb.prange(F.shape[0]):
        for j in range(F.shape[1]):
            g = gx[i] * gy[j]
            for k in range(F.shape[2]):
                F[i, j, k] *= g * gz[k]


def gauss(a, s, h):
    n = a.shape
    F = sf.rfftn(a, workers=NT)
    k = [np.fft.fftfreq(n[0], h), np.fft.fftfreq(n[1], h), np.fft.rfftfreq(n[2], h)]
    _mul(F, *[np.exp(-0.5 * (2 * np.pi * q * s) ** 2).astype('f4') for q in k])
    return sf.irfftn(F, s=n, workers=NT, overwrite_x=True)


@nb.njit(cache=True, parallel=True)
def _ratio(D, R, floor):
    """galaxies over randoms, minus one. 9 where there are too few randoms to tell"""
    for i in nb.prange(D.shape[0]):
        for j in range(D.shape[1]):
            for k in range(D.shape[2]):
                D[i, j, k] = D[i, j, k] / R[i, j, k] - 1 if R[i, j, k] > floor else 9.0


@nb.njit(cache=True, parallel=True)
def _minima(f, reach):
    """cells below the mean and lower than the neighbours: all 26 (reach 3) or only the 6 that share a face (reach 1)"""
    n0, n1, n2 = f.shape
    out = [np.empty(0, np.int64) for _ in range(n0)]
    for i in nb.prange(1, n0 - 1):
        o = np.empty(n1 * n2 // 2 + 1, np.int64)
        c = 0
        for j in range(1, n1 - 1):
            for k in range(1, n2 - 1):
                u = f[i, j, k]
                if (
                    u >= 0
                    or f[i, j, k - 1] < u
                    or f[i, j, k + 1] < u
                    or f[i, j - 1, k] < u
                    or f[i, j + 1, k] < u
                    or f[i - 1, j, k] < u
                    or f[i + 1, j, k] < u
                ):
                    continue
                low = True
                if reach > 1:
                    for a in range(i - 1, i + 2):
                        for b in range(j - 1, j + 2):
                            for e in range(k - 1, k + 2):
                                if f[a, b, e] < u:
                                    low = False
                if low:
                    o[c] = (i * n1 + j) * n2 + k
                    c += 1
        out[i] = o[:c].copy()
    return out


@nb.njit(cache=True, parallel=True)
def _down(f, root):
    """each cell points to its lowest neighbour. The cells in root (sorted) point to themselves"""
    n0, n1, n2 = f.shape
    p = np.empty(n0 * n1 * n2, np.int64)
    for i in nb.prange(n0):
        for j in range(n1):
            for k in range(n2):
                w = (i * n1 + j) * n2 + k
                low = f[i, j, k]
                if low > 8:
                    p[w] = -1
                    continue
                m = w
                for a in range(max(i - 1, 0), min(i + 2, n0)):
                    for b in range(max(j - 1, 0), min(j + 2, n1)):
                        for c in range(max(k - 1, 0), min(k + 2, n2)):
                            if f[a, b, c] < low:
                                low = f[a, b, c]
                                m = (a * n1 + b) * n2 + c
                p[w] = m
    for q in root:
        p[q] = q
    return p


@nb.njit(cache=True)
def _valleys(p, f, root, owner, nv):
    """follow the pointers down; then the volume of each void's valley in cells, and of its part below the mean density"""
    for q in range(len(p)):
        if p[q] < 0:
            continue
        r = q
        while p[r] != r:
            r = p[r]
        s = q
        while p[s] != r:
            t = p[s]
            p[s] = r
            s = t
    core = np.zeros(nv)
    size = np.zeros(nv)
    own = np.full(len(p) if len(root) == 0 else root[-1] + 1, -1, np.int32)
    for q in range(len(root)):
        own[root[q]] = owner[q]
    for q in range(len(p)):
        if p[q] >= 0 and p[q] < len(own):
            v = own[p[q]]
            if v >= 0:
                size[v] += 1
                core[v] += f[q] < 0
    return size, core


# ---------------------------------------------------------------- the galaxies themselves


@nb.njit(cache=True)
def _cells(x, lo, c, m0, m1, m2):
    """sort points into cubes of side c: where each cube starts, and the order"""
    ix = np.empty(len(x), np.int64)
    for q in range(len(x)):
        ix[q] = (
            min(max(int((x[q, 0] - lo[0]) / c), 0), m0 - 1) * m1
            + min(max(int((x[q, 1] - lo[1]) / c), 0), m1 - 1)
        ) * m2 + min(max(int((x[q, 2] - lo[2]) / c), 0), m2 - 1)
    ct = np.zeros(m0 * m1 * m2 + 1, np.int64)
    for q in ix:
        ct[q + 1] += 1
    st = np.cumsum(ct)
    pos = st.copy()
    o = np.empty(len(x), np.int64)
    for q in range(len(x)):
        o[pos[ix[q]]] = q
        pos[ix[q]] += 1
    return st, o


@nb.njit(cache=True, nogil=True)
def _bell(p, x, w, st, lo, cs, m0, m1, m2, R, s2, t):
    """W = the points around p, weighted with a Gaussian that ends smoothly at R: its value and its slope are zero there. t gets W, the slope of ln W (3) and its
    curvature (6: xx yy zz xy xz yz)"""
    s = int(np.ceil(R / cs))
    a0 = int((p[0] - lo[0]) / cs)
    b0 = int((p[1] - lo[1]) / cs)
    c0 = int((p[2] - lo[2]) / cs)
    t[:] = 0.0
    W = 0.0
    E = 0.0
    U = 0.5 * R * R / s2
    z = np.exp(-U)
    for a in range(max(a0 - s, 0), min(a0 + s + 1, m0)):
        for b in range(max(b0 - s, 0), min(b0 + s + 1, m1)):
            q0 = (a * m1 + b) * m2
            u0 = max(c0 - s, 0)
            u1 = min(c0 + s + 1, m2)
            if u1 <= u0:
                continue
            for q in range(st[q0 + u0], st[q0 + u1]):
                x0 = x[q, 0] - p[0]
                x1 = x[q, 1] - p[1]
                x2 = x[q, 2] - p[2]
                u = 0.5 * (x0 * x0 + x1 * x1 + x2 * x2) / s2
                if u < U:
                    e = np.exp(-u)
                    W += w[q] * (e - z * (1 + U - u))
                    k = w[q] * (e - z)
                    E += k
                    t[1] += k * x0
                    t[2] += k * x1
                    t[3] += k * x2
                    k = w[q] * e
                    t[4] += k * x0 * x0
                    t[5] += k * x1 * x1
                    t[6] += k * x2 * x2
                    t[7] += k * x0 * x1
                    t[8] += k * x0 * x2
                    t[9] += k * x1 * x2
    t[0] = W
    if W > 0:
        t[1:4] /= W * s2
        t[4:] /= W * s2 * s2
        t[4:7] -= E / (W * s2)
        t[4] -= t[1] ** 2
        t[5] -= t[2] ** 2
        t[6] -= t[3] ** 2
        t[7] -= t[1] * t[2]
        t[8] -= t[1] * t[3]
        t[9] -= t[2] * t[3]


@nb.njit(cache=True, parallel=True)
def _slide(c, g, wg, sg, r, wr, sr, lo, cs, m0, m1, m2, sig, cut, nit, tol, far):
    """from each start, go down ln(galaxies / randoms) to its low point, with Newton's steps. Returns the place, the depth, the
    curvature there (three numbers, in units of 1 / sig^2, smallest first), and how it ended: 1 arrived, 0 out of steps, -1 no galaxies or no randoms in reach, -2 went too far, -3 a saddle
    """
    n = len(c)
    out = c.copy()
    val = np.zeros(n)
    end = np.zeros(n, np.int64)
    curv = np.zeros((n, 3))
    R = cut * sig
    s2 = sig * sig
    for v in nb.prange(n):
        p = c[v].copy()
        q = c[v].copy()
        d = np.zeros(3)
        G = np.zeros(10)
        Q = np.zeros(10)
        H = np.zeros((3, 3))
        old = 1e99
        back = 1.0
        for it in range(nit):
            _bell(q, g, wg, sg, lo, cs, m0, m1, m2, R, s2, G)
            _bell(q, r, wr, sr, lo, cs, m0, m1, m2, R, s2, Q)
            if G[0] <= 1e-5 * Q[0]:
                end[v] = -1
                break
            f = np.log(G[0] / Q[0])
            if f > old + 1e-12 and back > 1e-4:
                back *= 0.4
                q[:] = p + back * d
                continue
            p[:] = q
            old = f
            back = 1.0
            t = G - Q
            H[0, 0] = t[4]
            H[1, 1] = t[5]
            H[2, 2] = t[6]
            H[0, 1] = H[1, 0] = t[7]
            H[0, 2] = H[2, 0] = t[8]
            H[1, 2] = H[2, 1] = t[9]
            e, ax = np.linalg.eigh(H)
            d[:] = 0.0
            for a in range(
                3
            ):  # along each axis of the surface: to the bottom of a bowl, and off the top of a ridge
                k = 0.0
                for b in range(3):
                    k += ax[b, a] * t[1 + b]
                k /= max(abs(e[a]), 0.01 / s2)
                for b in range(3):
                    d[b] -= k * ax[b, a]
                curv[v, a] = e[a] * s2
            m = np.sqrt((d**2).sum())
            if m < tol:
                end[v] = 1 if e[0] > 0 else -3
                break  # a saddle if it is lower on some side
            if m > 0.5 * sig:
                d *= 0.5 * sig / m
            q[:] = p + d
            if ((q - c[v]) ** 2).sum() > far * far:
                end[v] = -2
                break
        out[v] = p
        val[v] = np.exp(old) - 1
    return out, val, end, curv


@nb.njit(cache=True, parallel=True)
def _shape(c, g, wg, sg, r, wr, sr, lo, cs, m0, m1, m2, sig, cuts, known):
    """at each low point: how fast ln(galaxies / randoms) rises along its three axes, and the three axes, one per row. Of the reaches in cuts it takes the one that _slide has used, which gives the known curvature"""
    n = len(c)
    val = np.full((n, 3), np.nan)
    axes = np.full((n, 3, 3), np.nan)
    s2 = sig * sig
    for v in nb.prange(n):
        G = np.zeros(10)
        Q = np.zeros(10)
        H = np.zeros((3, 3))
        miss = 1e99
        for cut in cuts:
            _bell(c[v], g, wg, sg, lo, cs, m0, m1, m2, cut * sig, s2, G)
            _bell(c[v], r, wr, sr, lo, cs, m0, m1, m2, cut * sig, s2, Q)
            if G[0] > 1e-5 * Q[0]:
                t = G - Q
                H[0, 0] = t[4]
                H[1, 1] = t[5]
                H[2, 2] = t[6]
                H[0, 1] = H[1, 0] = t[7]
                H[0, 2] = H[2, 0] = t[8]
                H[1, 2] = H[2, 1] = t[9]
                e, a = np.linalg.eigh(H)
                off = np.abs(e * s2 - known[v]).sum()
                if off < miss:
                    miss = off
                    val[v] = e * s2
                    axes[v] = a.T
    return val, axes


@nb.njit(cache=True, parallel=True)
def _profile(c, x, w, st, lo, cs, m0, m1, m2, dr, nr):
    H = np.zeros((len(c), nr))
    R = dr * nr
    s = int(np.ceil(R / cs))
    for v in nb.prange(len(c)):
        a0 = int((c[v, 0] - lo[0]) / cs)
        b0 = int((c[v, 1] - lo[1]) / cs)
        c0 = int((c[v, 2] - lo[2]) / cs)
        for a in range(max(a0 - s, 0), min(a0 + s + 1, m0)):
            for b in range(max(b0 - s, 0), min(b0 + s + 1, m1)):
                q0 = (a * m1 + b) * m2
                u0 = max(c0 - s, 0)
                u1 = min(c0 + s + 1, m2)
                if u1 <= u0:
                    continue
                for q in range(st[q0 + u0], st[q0 + u1]):
                    d = (x[q, 0] - c[v, 0]) ** 2 + (x[q, 1] - c[v, 1]) ** 2 + (x[q, 2] - c[v, 2]) ** 2
                    if d < R * R:
                        H[v, int(np.sqrt(d) / dr)] += w[q]
    return H


def profile(c, x, w, dr=4.0, nr=30, cs=20.0):
    """weighted number of points in shells of width dr around each centre"""
    lo = np.minimum(x.min(0), c.min(0)) - 1.0
    m = np.ceil((np.maximum(x.max(0), c.max(0)) + 1 - lo) / cs).astype(int)
    st, o = _cells(x, lo, cs, *m)
    return _profile(c, x[o], w[o], st, lo, cs, *m, dr, nr)


def distinct(p, f, d):
    """which of the arrivals to keep, and for each arrival the one kept in its place: within d of each other they are the same low point, and the deepest stays"""
    o = np.argsort(f, kind='stable')
    near = cKDTree(p).query_ball_point(p, d)
    to = np.full(len(p), -1)
    for i in o:
        if to[i] < 0:
            for j in near[i]:
                if to[j] < 0:
                    to[j] = i
    keep = np.flatnonzero(to == np.arange(len(p)))
    new = np.full(len(p), -1)
    new[keep] = np.arange(len(keep))
    return keep, new[to]


class Sample:
    """galaxies and random points of one patch of sky and one slice of redshift, with weights, and the survey's outline"""

    def __init__(s, gal, ran, w_gal=None, w_ran=None, outline=None, pad=60.0, volume=None):
        s.outline = outline
        s.g, s.r = np.ascontiguousarray(gal, 'f8'), np.ascontiguousarray(ran, 'f8')
        s.wg = np.ones(len(s.g)) if w_gal is None else np.asarray(w_gal, 'f8')
        s.wr = np.ones(len(s.r)) if w_ran is None else np.asarray(w_ran, 'f8')
        s.wr = s.wr * s.wg.sum() / s.wr.sum()
        s.lo, s.hi = s.r.min(0) - pad, s.r.max(0) + pad
        s.time = {}
        if volume is None and outline:
            volume = outline.volume()
        if volume is None:  # cubes of 10 Mpc/h that hold a random point
            m = np.ceil((s.hi - s.lo) / 10.0).astype(np.int64) + 1
            k = np.floor((s.r - s.r.min(0) + 5.0) / 10.0).astype(np.int64)
            volume = (np.bincount((k[:, 0] * m[1] + k[:, 1]) * m[2] + k[:, 2]) > 0).sum() * 1e3
        s.volume = volume
        s.density = s.wg.sum() / volume
        s.spacing = s.density ** (-1 / 3)

    def _field(s, sig, h, shift):
        """the smoothed contrast on a grid that starts shift cells earlier"""
        lo = s.lo - shift * h
        n = [sf.next_fast_len(int(np.ceil(l / h)) + 1, real=True) for l in s.hi - lo]
        c = np.sqrt(max(sig**2 - h**2 / 6, 0))  # the grid itself smooths by h^2 / 6
        R = gauss(deposit(s.r, s.wr, *n, lo, h), c, h)
        f = gauss(deposit(s.g, s.wg, *n, lo, h), c, h)
        _ratio(f, R, 0.1 * s.density * h**3)
        return f, lo, n

    def find(s, smooth=1.0, sigma=None, cell=0.5, shift=0.0, cut=4.0, same=0.3, others=(0.5,), reach0=1):
        t = [time.time()]
        tick = lambda k: (
            s.time.__setitem__(k, s.time.get(k, 0) + time.time() - t[0]),
            t.__setitem__(0, time.time()),
        )
        sig = float(sigma or smooth * s.spacing)
        h = cell * sig
        at = lambda i, lo, n: (np.stack([i // (n[1] * n[2]), i // n[2] % n[1], i % n[2]], 1) + 0.5) * h + lo
        more = []
        for q in others:
            f, lo, n = s._field(sig, h, shift + q)
            more.append(at(np.concatenate(_minima(f, reach0)), lo, n))
            del f  # other grids, a part of a cell away, only for more starts
        f, lo, n = s._field(sig, h, shift)
        root = np.concatenate(_minima(f, 3))
        start = np.concatenate(
            [at(root, lo, n), at(np.setdiff1d(np.concatenate(_minima(f, reach0)), root), lo, n)] + more
        )
        live = np.ones(len(start), bool)
        if s.outline:
            live = s.outline.window(start, sig) > 0.3  # starts far outside the survey lead nowhere
        tick('grid')
        l0 = s.lo - 5 * sig
        m = np.ceil((s.hi + 5 * sig - l0) / sig).astype(int)
        sg, og = _cells(s.g, l0, sig, *m)
        sr, o_ = _cells(s.r, l0, sig, *m)
        p, d, e, end = start.copy(), np.zeros(len(start)), np.zeros((len(start), 3)), np.full(len(start), -9)
        for reach in (cut, 1.5 * cut, 2 * cut):  # look further only where no galaxy is in reach
            i = np.flatnonzero(live & ((end == -9) | (end == -1)))
            if len(i):
                p[i], d[i], end[i], e[i] = _slide(
                    start[i],
                    s.g[og],
                    s.wg[og],
                    sg,
                    s.r[o_],
                    s.wr[o_],
                    sr,
                    l0,
                    sig,
                    *m,
                    sig,
                    reach,
                    200,
                    1e-3 * sig,
                    8.0 * sig,
                )
        ok = (end == 1) & (d < 0)
        s.ends = {k: int((end == k).sum()) for k in (1, 0, -1, -2, -3)}
        if s.outline:
            i = np.flatnonzero(ok)
            ok[i] = s.outline.inside(p[i]) & (s.outline.window(p[i], sig) > 0.5)
        tick('slide')
        good = np.flatnonzero(ok)
        keep, to = distinct(p[good], d[good], same * sig)
        own = np.full(len(start), -1)
        own[good] = to
        k = good[keep]
        pos = p[k]
        i = np.floor((pos - lo) / h).astype(np.int64)
        i = np.clip(i, 0, np.array(n) - 1)
        i = (i[:, 0] * n[1] + i[:, 1]) * n[2] + i[
            :, 2
        ]  # a void that this grid missed gets its own cell as a root
        new = np.setdiff1d(np.arange(len(k)), own[: len(root)])
        r = np.concatenate([root, i[new]])
        w = np.concatenate([own[: len(root)], new])
        r, u = np.unique(r[::-1], return_index=True)
        w = w[::-1][u]
        size, core = _valleys(_down(f, r), f.ravel(), r, w.astype(np.int64), len(k))
        q = (3 / 4 / np.pi) ** (1 / 3) * h
        tick('valleys')
        return dict(
            pos=pos,
            depth=d[k],
            curvature=e[k],
            axes=s.shape(pos, sig, e[k], cut)[1],
            r_core=q * core ** (1 / 3),
            r_zone=q * size ** (1 / 3),
            sigma=sig,
            cells=int(np.prod(n)),
        )

    def shape(s, c, sig, known, cut=4.0):
        """for low points that find gave, with their known curvature: the curvature again, and the direction of the three axes, the long one first, as unit vectors"""
        l0 = s.lo - 5 * sig
        m = np.ceil((s.hi + 5 * sig - l0) / sig).astype(int)
        sg, og = _cells(s.g, l0, sig, *m)
        sr, o_ = _cells(s.r, l0, sig, *m)
        return _shape(
            np.ascontiguousarray(c, 'f8'),
            s.g[og],
            s.wg[og],
            sg,
            s.r[o_],
            s.wr[o_],
            sr,
            l0,
            sig,
            *m,
            sig,
            np.array([cut, 1.5 * cut, 2 * cut]),
            np.asarray(known, 'f8'),
        )
