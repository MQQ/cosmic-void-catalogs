"""The grid finder of prototype/voidlayer.py on a box-shaped grid, in single precision, on several threads. Written to measure its cost at survey size."""

import os
import time
import numpy as np
import numba as nb
import scipy.fft as sf

NT = int(os.environ.get('NT', '8'))
nb.set_num_threads(min(NT, nb.config.NUMBA_NUM_THREADS))


@nb.njit(cache=True, nogil=True)
def deposit(x, w, n0, n1, n2, lo, h):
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
    F = sf.rfftn(a, workers=NT, overwrite_x=False)
    g = [np.exp(-0.5 * (2 * np.pi * np.fft.fftfreq(n[q], h) * s) ** 2).astype('f4') for q in (0, 1)] + [
        np.exp(-0.5 * (2 * np.pi * np.fft.rfftfreq(n[2], h) * s) ** 2).astype('f4')
    ]
    _mul(F, *g)
    return sf.irfftn(F, s=n, workers=NT, overwrite_x=True)


@nb.njit(cache=True, parallel=True)
def _down(f, ok):
    n0, n1, n2 = f.shape
    p = np.empty(n0 * n1 * n2, np.int64)
    for i in nb.prange(n0):
        for j in range(n1):
            for k in range(n2):
                w = (i * n1 + j) * n2 + k
                if not ok[i, j, k]:
                    p[w] = -1
                    continue
                low = f[i, j, k]
                m = w
                for a in range(max(i - 1, 0), min(i + 2, n0)):
                    for b in range(max(j - 1, 0), min(j + 2, n1)):
                        for c in range(max(k - 1, 0), min(k + 2, n2)):
                            if ok[a, b, c] and f[a, b, c] < low:
                                low = f[a, b, c]
                                m = (a * n1 + b) * n2 + c
                p[w] = m
    return p


@nb.njit(cache=True)
def _roots(p):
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


@nb.njit(cache=True)
def _stat(p, f, idx, nv):
    core = np.zeros(nv)
    size = np.zeros(nv)
    for q in range(len(p)):
        if p[q] >= 0 and idx[p[q]] >= 0:
            v = idx[p[q]]
            size[v] += 1
            if f[q] < 0:
                core[v] += 1
    return size, core


@nb.njit(cache=True)
def _cells(x, lo, c, m0, m1, m2):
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


@nb.njit(cache=True, parallel=True)
def _prof(c, x, w, st, lo, cs, m0, m1, m2, dr, nr):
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
                for q in range(st[q0 + max(c0 - s, 0)], st[q0 + min(c0 + s + 1, m2)]):
                    d = (x[q, 0] - c[v, 0]) ** 2 + (x[q, 1] - c[v, 1]) ** 2 + (x[q, 2] - c[v, 2]) ** 2
                    if d < R * R:
                        H[v, int(np.sqrt(d) / dr)] += w[q]
    return H


def profiles(c, x, w, dr=4.0, nr=30, cs=20.0):
    lo = np.minimum(x.min(0), c.min(0)) - 1.0
    m = np.ceil((np.maximum(x.max(0), c.max(0)) + 1 - lo) / cs).astype(int)
    st, o = _cells(x, lo, cs, *m)
    return _prof(c, x[o], w[o], st, lo, cs, *m, dr, nr)


class Region:
    """galaxies and randoms of one slice, with weights"""

    def __init__(s, g, r, wg=None, wr=None, pad=60.0, log=None):
        s.g, s.r = np.asarray(g, 'f8'), np.asarray(r, 'f8')
        s.wg = np.ones(len(g), 'f4') if wg is None else wg.astype('f4')
        s.wr = np.ones(len(r), 'f4') if wr is None else wr.astype('f4')
        s.pad = pad
        s.t = {}
        s.lo, s.hi = s.r.min(0) - pad, s.r.max(0) + pad
        q = 10.0
        k = np.floor((s.r - s.lo) / q).astype(np.int64)
        m = np.ceil((s.hi - s.lo) / q).astype(np.int64) + 1
        occ = np.bincount((k[:, 0] * m[1] + k[:, 1]) * m[2] + k[:, 2], minlength=int(m.prod()))
        s.vol = (occ > 0).sum() * q**3
        s.n = s.wg.sum() / s.vol
        s.mps = s.n ** (-1 / 3)

    def find(s, smooth, cell=0.5, cover_r=30.0, min_cover=0.95):
        T = [time.time()]
        tick = lambda k: (
            s.t.__setitem__(k, s.t.get(k, 0) + time.time() - T[0]),
            T.__setitem__(0, time.time()),
        )
        sig = smooth * s.mps
        h = cell * sig
        n = [sf.next_fast_len(int(np.ceil(l / h)), real=True) for l in (s.hi - s.lo)]
        s.shape = n
        D = deposit(s.g, s.wg, *n, s.lo, h)
        R = deposit(s.r, s.wr, *n, s.lo, h)
        R *= s.wg.sum() / s.wr.sum()
        tick('grid')
        Rg = gauss(R, sig, h)
        R1 = gauss(R, 1.5 * h, h)
        inside = R1 > 0.05 * np.median(R[R > 0])
        del R
        for _ in range(2):
            inside &= R1 > 0.5 * Rg / np.maximum(gauss(inside.astype('f4'), sig, h), 1e-3)
        del R1
        ok = inside & (gauss(inside.astype('f4'), sig, h) > 0.5)
        f = gauss(D, sig, h) / np.maximum(Rg, 1e-9) - 1
        f[~ok] = 9.0
        del D, Rg
        tick('smooth')
        p = _down(f, ok)
        _roots(p)
        N = f.size
        root = np.flatnonzero(p == np.arange(N))
        f1 = f.ravel()
        root = root[f1[root] < 0]
        idx = np.full(N, -1, np.int32)
        idx[root] = np.arange(len(root))
        size, core = _stat(p, f1, idx, len(root))
        del p, idx
        tick('watershed')
        i, j, k = root // (n[1] * n[2]), root // n[2] % n[1], root % n[2]
        c = np.stack([i, j, k], 1).astype(float)
        f0 = f1[root]
        rim = np.zeros(len(root), bool)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for e in (-1, 0, 1):
                    rim |= ~ok[
                        np.clip(i + a, 0, n[0] - 1), np.clip(j + b, 0, n[1] - 1), np.clip(k + e, 0, n[2] - 1)
                    ]
        for a in range(3):
            o = np.eye(3, dtype=int)[a]
            fp = f[i + o[0], j + o[1], k + o[2]]
            fm = f[i - o[0], j - o[1], k - o[2]]
            st = 0.5 * (fm - fp) / np.maximum(fm + fp - 2 * f0, 1e-9)
            c[:, a] += np.where((fp < 8) & (fm < 8), np.clip(st, -0.5, 0.5), 0)
        pos = (c + 0.5) * h + s.lo
        keep = ~rim
        pos, f0, core, size = pos[keep], f0[keep], core[keep], size[keep]
        rng = np.random.default_rng(1)
        u = rng.normal(size=(600, 3))
        u *= (cover_r * rng.random(600) ** (1 / 3) / np.sqrt((u**2).sum(1)))[:, None]
        cov = np.zeros(len(pos))
        for q in u:
            z = np.floor((pos + q - s.lo) / h).astype(int)
            m = ((z >= 0) & (z < n)).all(1)
            z = np.clip(z, 0, np.array(n) - 1)
            cov += inside[z[:, 0], z[:, 1], z[:, 2]] & m
        cov /= len(u)
        z = np.argwhere(inside)
        z = z[rng.integers(0, len(z), 20000)] + rng.random((20000, 3))
        y = z * h + s.lo
        cc = np.zeros(len(y))
        for q in u[:300]:
            z = np.floor((y + q - s.lo) / h).astype(int)
            m = ((z >= 0) & (z < n)).all(1)
            z = np.clip(z, 0, np.array(n) - 1)
            cc += inside[z[:, 0], z[:, 1], z[:, 2]] & m
        s.inside_share = float((cc / 300 >= min_cover).mean())
        tick('edges')
        G = profiles(pos, s.g, s.wg)
        Q = profiles(pos, s.r, s.wr) * s.wg.sum() / s.wr.sum()
        tick('counts')
        e = (3 / 4 / np.pi) ** (1 / 3) * h
        return dict(
            pos=pos,
            dmin=f0,
            r_core=e * core ** (1 / 3),
            r_zone=e * size ** (1 / 3),
            cover=cov,
            G=G,
            Q=Q,
            sig=sig,
            cells=N,
            vol=inside.sum() * h**3,
        )
