"""Shared tools for the December 2026 finder test: finders that accept a periodic cuboid, and pair counts split by sub-box."""

import os
import numpy as np
import numba as nb
import scipy.fft as sf

NT = int(os.environ.get('NT', '1'))


# ---------- fields on a periodic cuboid ----------
@nb.njit(cache=True)
def _cic(x, s, n):
    d = np.zeros((n[0], n[1], n[2]))
    for q in range(len(x)):
        X = x[q, 0] * s[0] - 0.5
        Y = x[q, 1] * s[1] - 0.5
        Z = x[q, 2] * s[2] - 0.5
        i = int(np.floor(X))
        j = int(np.floor(Y))
        k = int(np.floor(Z))
        a = X - i
        b = Y - j
        c = Z - k
        for e in range(2):
            for f in range(2):
                for g in range(2):
                    d[(i + e) % n[0], (j + f) % n[1], (k + g) % n[2]] += (
                        (a if e else 1 - a) * (b if f else 1 - b) * (c if g else 1 - c)
                    )
    return d


def contrast(x, Ls, n):
    n = np.asarray(n)
    d = _cic(x, n / Ls, n)
    return d * d.size / len(x) - 1


def ksq(n, Ls):
    kx, ky = (np.fft.fftfreq(n[a], Ls[a] / n[a]) * 2 * np.pi for a in (0, 1))
    kz = np.fft.rfftfreq(n[2], Ls[2] / n[2]) * 2 * np.pi
    return kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2


def smooth(d, Ls, r, kind='gauss'):
    k2 = ksq(d.shape, Ls)
    if kind == 'gauss':
        w = np.exp(-0.5 * k2 * r * r)
    else:
        q = np.sqrt(k2) * r
        q[0, 0, 0] = 1
        w = 3 * (np.sin(q) - q * np.cos(q)) / q**3
        w[0, 0, 0] = 1
    return sf.irfftn(sf.rfftn(d, workers=NT) * w, s=d.shape, workers=NT)


@nb.njit(cache=True)
def _ws(f, full):
    n0, n1, n2 = f.shape
    N = n0 * n1 * n2
    p = np.empty(N, np.int64)
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                b = f[i, j, k]
                w = (i * n1 + j) * n2 + k
                m = w
                for a in range(-1, 2):
                    for c in range(-1, 2):
                        for e in range(-1, 2):
                            if not full and abs(a) + abs(c) + abs(e) != 1:
                                continue
                            I, J, K = (i + a) % n0, (j + c) % n1, (k + e) % n2
                            q = f[I, J, K]
                            if q < b:
                                b = q
                                m = (I * n1 + J) * n2 + K
                p[w] = m
    for q in range(N):
        r = q
        while p[r] != r:
            r = p[r]
        s = q
        while p[s] != r:
            t = p[s]
            p[s] = r
            s = t
    return p


@nb.njit(cache=True)
def _bary(p, idx, f, n0, n1, n2, nv):
    """centre of each basin weighted by 1/density, as REVOLVER does, plus cell counts and mean density"""
    c = np.zeros((nv, 3))
    w = np.zeros(nv)
    ct = np.zeros(nv)
    core = np.zeros(nv)
    s = np.zeros(nv)
    for q in range(len(p)):
        v = idx[p[q]]
        if v < 0:
            continue
        r = p[q]
        i, j, k = q // (n1 * n2), (q // n2) % n1, q % n2
        a, b, e = r // (n1 * n2), (r // n2) % n1, r % n2
        di, dj, dk = i - a, j - b, k - e
        if di > n0 // 2:
            di -= n0
        if di < -(n0 // 2):
            di += n0
        if dj > n1 // 2:
            dj -= n1
        if dj < -(n1 // 2):
            dj += n1
        if dk > n2 // 2:
            dk -= n2
        if dk < -(n2 // 2):
            dk += n2
        d = f.ravel()[q] + 1
        u = 1 / max(d, 1e-6)
        c[v, 0] += u * di
        c[v, 1] += u * dj
        c[v, 2] += u * dk
        w[v] += u
        ct[v] += 1
        s[v] += d - 1
        if d < 1:
            core[v] += 1
    for v in range(nv):
        for a in range(3):
            c[v, a] /= w[v]
        s[v] /= ct[v]
    return c, ct, core, s


def gridws(x, Ls, sig=1.0, cell=0.310175, full=False, field=None, node=False):
    """grid watershed. sig, cell in units of the mean galaxy spacing. full: 26 neighbours, else 6 (REVOLVER).
    returns dict: vox (centre of the emptiest cell), par (sub-cell centre), bary, R (whole basin), Rc (cells below the mean), dmin, dav
    """
    Ls = np.asarray(Ls, float)
    mps = (Ls.prod() / len(x)) ** (1 / 3)
    n = [int(np.floor(l / (cell * mps))) for l in Ls] if field is None else list(field.shape)
    off = 0.5 * Ls / np.array(n) if node else 0.0  # node: grid points at i*h, REVOLVER's convention
    d = smooth(contrast(np.mod(x + off, Ls), Ls, n), Ls, sig * mps) if field is None else field
    p = _ws(d, full)
    r = np.unique(p)
    r = r[d.ravel()[r] < 0]
    idx = -np.ones(d.size, np.int64)
    idx[r] = np.arange(len(r))
    n0, n1, n2 = n
    b, ct, core, dav = _bary(p, idx, d, n0, n1, n2, len(r))
    h = Ls / np.array(n)
    v = h.prod()
    i, j, k = r // (n1 * n2), (r // n2) % n1, r % n2
    c = np.stack([i, j, k], 1).astype(float)
    par = c.copy()
    f0 = d[i, j, k]
    for a in range(3):
        o = [0, 0, 0]
        o[a] = 1
        fp = d[(i + o[0]) % n0, (j + o[1]) % n1, (k + o[2]) % n2]
        fm = d[(i - o[0]) % n0, (j - o[1]) % n1, (k - o[2]) % n2]
        par[:, a] += np.clip(0.5 * (fm - fp) / np.maximum(fm + fp - 2 * f0, 1e-12), -0.5, 0.5)
    rad = lambda m: (3 * m * v / 4 / np.pi) ** (1 / 3)
    return (
        dict(
            vox=((c + 0.5) * h - off) % Ls,
            par=((par + 0.5) * h - off) % Ls,
            bary=((c + b + 0.5) * h - off) % Ls,
            R=rad(ct),
            Rc=rad(core),
            dmin=f0,
            dav=dav,
        ),
        d,
    )


# ---------- Voronoi watershed: the same voids as VIDE 2.0 with its default of no merging ----------
FACES = np.array([[1, 2, 3, 0], [0, 2, 3, 1], [0, 1, 3, 2], [0, 1, 2, 3]])


@nb.njit(cache=True, fastmath=True)
def _tets(p, T, org, n):
    """Voronoi volume of the first n points from the Delaunay tetrahedra (signed orthoschemes)"""
    vol = np.zeros(n)
    C = np.empty((len(T), 3))
    R = np.empty(len(T))
    for t in range(len(T)):
        x0, y0, z0 = p[T[t, 0]]
        ux, uy, uz = p[T[t, 1], 0] - x0, p[T[t, 1], 1] - y0, p[T[t, 1], 2] - z0
        vx, vy, vz = p[T[t, 2], 0] - x0, p[T[t, 2], 1] - y0, p[T[t, 2], 2] - z0
        wx, wy, wz = p[T[t, 3], 0] - x0, p[T[t, 3], 1] - y0, p[T[t, 3], 2] - z0
        ax, ay, az = vy * wz - vz * wy, vz * wx - vx * wz, vx * wy - vy * wx
        bx, by, bz = wy * uz - wz * uy, wz * ux - wx * uz, wx * uy - wy * ux
        gx, gy, gz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        det = 2 * (ux * ax + uy * ay + uz * az)
        if abs(det) < 1e-10:
            C[t] = np.nan
            R[t] = 0.0
            continue
        U, V_, W_ = ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz, wx * wx + wy * wy + wz * wz
        cx, cy, cz = (
            (U * ax + V_ * bx + W_ * gx) / det,
            (U * ay + V_ * by + W_ * gy) / det,
            (U * az + V_ * bz + W_ * gz) / det,
        )
        R[t] = np.sqrt(cx * cx + cy * cy + cz * cz)
        cx += x0
        cy += y0
        cz += z0
        C[t, 0] = cx
        C[t, 1] = cy
        C[t, 2] = cz
        for f in range(4):
            A = p[T[t, FACES[f, 0]]]
            B = p[T[t, FACES[f, 1]]]
            D = p[T[t, FACES[f, 2]]]
            O = p[T[t, FACES[f, 3]]]
            ex, ey, ez = B[0] - A[0], B[1] - A[1], B[2] - A[2]
            hx, hy, hz = D[0] - A[0], D[1] - A[1], D[2] - A[2]
            nx, ny, nz = ey * hz - ez * hy, ez * hx - ex * hz, ex * hy - ey * hx
            n2 = nx * nx + ny * ny + nz * nz
            if n2 < 1e-16:
                continue
            nn = 1 / np.sqrt(n2)
            hs = (O[0] - A[0]) * nx + (O[1] - A[1]) * ny + (O[2] - A[2]) * nz
            ht = ((cx - A[0]) * nx + (cy - A[1]) * ny + (cz - A[2]) * nz) * nn
            if hs < 0:
                ht = -ht
            # squared sides opposite to A, B, D; the signed distance of the face centre from each side is side/2 * cot(opposite angle)
            sAB, sAD = ex * ex + ey * ey + ez * ez, hx * hx + hy * hy + hz * hz
            qx, qy, qz = D[0] - B[0], D[1] - B[1], D[2] - B[2]
            sBD = qx * qx + qy * qy + qz * qz
            k = (
                0.5 * nn * 0.125 / 3
            )  # l * (l/2 cot) / 2 * ht / 6 with cot = (sum of adjacent squares - own square) / (2 * |n|)
            VAB = sAB * (sAD + sBD - sAB) * k * ht
            VAD = sAD * (sAB + sBD - sAD) * k * ht
            VBD = sBD * (sAB + sAD - sBD) * k * ht
            a, b, d = T[t, FACES[f, 0]], T[t, FACES[f, 1]], T[t, FACES[f, 2]]
            if a < n:
                vol[a] += VAB + VAD
            if b < n:
                vol[b] += VAB + VBD
            if d < n:
                vol[d] += VAD + VBD
    return vol, C, R


@nb.njit(cache=True)
def _best(T, org, vol, n):
    """emptiest neighbour of every point, and for every point the tetrahedron with the emptiest other three corners"""
    b = np.arange(n)
    bt = -np.ones(n, np.int64)
    key = np.zeros((n, 3))
    v = np.empty(3)
    for t in range(len(T)):
        for q in range(4):
            if T[t, q] >= n:
                continue
            i = T[t, q]
            s = 0
            for r in range(4):
                if r == q:
                    continue
                j = org[T[t, r]]
                v[s] = vol[j]
                s += 1
                if vol[j] > vol[b[i]]:
                    b[i] = j
            if v[0] < v[1]:
                v[0], v[1] = v[1], v[0]
            if v[1] < v[2]:
                v[1], v[2] = v[2], v[1]
            if v[0] < v[1]:
                v[0], v[1] = v[1], v[0]
            if v[0] > key[i, 0] or (
                v[0] == key[i, 0] and (v[1] > key[i, 1] or (v[1] == key[i, 1] and v[2] > key[i, 2]))
            ):
                key[i] = v
                bt[i] = t
    return b, bt


@nb.njit(cache=True)
def _zones(b, x, vol, Ls):
    n = len(b)
    p = b.copy()
    for q in range(n):
        r = q
        while p[r] != r:
            r = p[r]
        s = q
        while p[s] != r:
            t = p[s]
            p[s] = r
            s = t
    c = np.zeros((n, 3))
    V = np.zeros(n)
    for q in range(n):
        r = p[q]
        V[r] += vol[q]
        for a in range(3):
            d = x[q, a] - x[r, a]
            d -= Ls[a] * np.round(d / Ls[a])
            c[r, a] += vol[q] * d
    return p, c, V


@nb.njit(cache=True)
def _overflow(T, org, z, vol, core):
    """ZOBOV's ratio for every zone: density where it first spills into a deeper zone, over its lowest density. The deepest zone gets infinity"""
    m = 0
    for t in range(len(T)):
        for a in range(3):
            for b in range(a + 1, 4):
                m += z[org[T[t, a]]] != z[org[T[t, b]]]
    A = np.empty(m, np.int64)
    B = np.empty(m, np.int64)
    w = np.empty(m)
    m = 0
    for t in range(len(T)):
        for a in range(3):
            for b in range(a + 1, 4):
                i, j = org[T[t, a]], org[T[t, b]]
                if z[i] != z[j]:
                    A[m] = z[i]
                    B[m] = z[j]
                    w[m] = min(vol[i], vol[j])
                    m += 1
    p = np.arange(len(core))
    top = np.arange(len(core))
    r = np.full(len(core), np.inf)
    for e in np.argsort(-w):  # links from the emptiest up
        i, j = A[e], B[e]
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        while p[j] != j:
            p[j] = p[p[j]]
            j = p[j]
        if i == j:
            continue
        if core[top[i]] < core[top[j]]:
            i, j = j, i  # i holds the deeper zone
        r[top[j]] = core[top[j]] / w[e]
        p[j] = i
    return r


def vide(x, Ls, buf=None, ridge=False):
    """dict: macro (VIDE's volume-weighted centre), circ (centre of the emptiest point, as in REVOLVER's ZOBOV route), R, dcore. Periodic cuboids"""
    from scipy.spatial import Delaunay

    Ls = np.asarray(Ls, float)
    x = np.mod(np.asarray(x, float), Ls)
    x = np.where(x >= Ls, 0, x)
    _, u = np.unique(np.round(x, 5), axis=0, return_index=True)
    x = x[np.sort(u)]
    n = len(x)
    mps = (Ls.prod() / n) ** (1 / 3)
    B = buf or 6.0 * mps
    P = [x]
    I = [np.arange(n)]
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                if a == b == c == 0:
                    continue
                y = x + np.array([a, b, c]) * Ls
                m = np.all((y > -B) & (y < Ls + B), 1)
                P.append(y[m])
                I.append(np.where(m)[0])
    p, org = np.concatenate(P), np.concatenate(I)
    T = Delaunay(p).simplices.astype(np.int64)
    T = T[(T < n).any(1)]
    vol, C, R = _tets(p, T, org, n)
    ok = np.isfinite(C[:, 0])
    if not np.all((C[ok] - R[ok, None] > -B) & (C[ok] + R[ok, None] < Ls + B)):
        if buf is None:
            return vide(x, Ls, 9 * mps, ridge)  # a cell reached the edge of the padding: use more
    b, bt = _best(T, org, vol, n)
    q, c, V = _zones(b, x, vol, Ls)
    r = np.unique(q)
    Rv = (3 * V[r] / 4 / np.pi) ** (1 / 3)
    g = Rv > mps
    r = r[g]
    o = dict(
        macro=np.mod(x[r] + c[r] / V[r][:, None], Ls),
        circ=np.mod(C[bt[r]], Ls),
        R=Rv[g],
        dcore=mps**3 / vol[r],
        volsum=vol.sum() / Ls.prod(),
    )
    if ridge:
        u, z = np.unique(q, return_inverse=True)
        o['ridge'] = _overflow(T, org, z.ravel(), vol, vol[u])[g]
    return o


# ---------- pair counts ----------
@nb.njit(cache=True)
def _link(x, Ls, ng):
    head = -np.ones(ng[0] * ng[1] * ng[2], np.int64)
    nxt = -np.ones(len(x), np.int64)
    for j in range(len(x)):
        h = ((int(x[j, 0] / Ls[0] * ng[0]) % ng[0]) * ng[1] + int(x[j, 1] / Ls[1] * ng[1]) % ng[1]) * ng[
            2
        ] + int(x[j, 2] / Ls[2] * ng[2]) % ng[2]
        nxt[j] = head[h]
        head[h] = j
    order = np.empty(len(x), np.int64)
    start = np.empty(len(head) + 1, np.int64)
    q = 0
    for h in range(len(head)):
        start[h] = q
        j = head[h]
        while j >= 0:
            order[q] = j
            q += 1
            j = nxt[j]
    start[len(head)] = q
    return start, order


@nb.njit(cache=True, fastmath=True)
def _pairs(c, lab, nlab, x, start, Ls, ng, smax, nb_):
    """sums of 1 and of the second Legendre polynomial over pairs, by label of the centre and separation"""
    o = np.zeros((nlab, nb_, 2))
    inv = nb_ / smax
    s2 = smax * smax
    K = np.empty(3, np.int64)
    for a in range(3):
        K[a] = int(np.ceil(smax / (Ls[a] / ng[a])))
    for i in range(len(c)):
        l = lab[i]
        if l < 0:
            continue
        i0, i1, i2 = int(c[i, 0] / Ls[0] * ng[0]), int(c[i, 1] / Ls[1] * ng[1]), int(c[i, 2] / Ls[2] * ng[2])
        for a in range(-K[0], K[0] + 1):
            A = i0 + a
            sx = 0.0
            if A < 0:
                A += ng[0]
                sx = -Ls[0]
            elif A >= ng[0]:
                A -= ng[0]
                sx = Ls[0]
            for b in range(-K[1], K[1] + 1):
                B = i1 + b
                sy = 0.0
                if B < 0:
                    B += ng[1]
                    sy = -Ls[1]
                elif B >= ng[1]:
                    B -= ng[1]
                    sy = Ls[1]
                for d in range(-K[2], K[2] + 1):
                    D = i2 + d
                    sz = 0.0
                    if D < 0:
                        D += ng[2]
                        sz = -Ls[2]
                    elif D >= ng[2]:
                        D -= ng[2]
                        sz = Ls[2]
                    h = (A * ng[1] + B) * ng[2] + D
                    for j in range(start[h], start[h + 1]):
                        dx = x[j, 0] + sx - c[i, 0]
                        dy = x[j, 1] + sy - c[i, 1]
                        dz = x[j, 2] + sz - c[i, 2]
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 < s2 and r2 > 1e-10:
                            m = int(np.sqrt(r2) * inv)
                            if m < nb_:
                                o[l, m, 0] += 1
                                o[l, m, 1] += 1.5 * dz * dz / r2 - 0.5
    return o


class Tracer:
    def __init__(s, x, Ls, cell=20.0):
        s.Ls = np.asarray(Ls, float)
        s.x = np.mod(x, s.Ls)
        s.x[s.x >= s.Ls] = 0
        s.ng = np.maximum(1, (s.Ls / cell).astype(np.int64))
        s.start, o = _link(s.x, s.Ls, s.ng)
        s.x = s.x[o]
        s.order = o

    def count(s, c, lab, nlab, smax=120.0, nbin=15):
        c = np.mod(c, s.Ls)
        c[c >= s.Ls] = 0
        return _pairs(c, np.asarray(lab, np.int64), nlab, s.x, s.start, s.Ls, s.ng, float(smax), nbin)


def subbox(c, Ls, m=4):
    i = np.minimum((np.mod(c, Ls) / Ls * m).astype(int), m - 1)
    return (i[:, 0] * m + i[:, 1]) * m + i[:, 2]


def galaxies(f, ax=2, F=1.0, eps=0.0):
    """positions with the line of sight on z: velocities scaled by F, then a volume-preserving stretch 1+eps between z and x, y"""
    p = np.fromfile(f, 'f4').reshape(-1, 6).astype('f8')
    L = 1024.0
    x = p[:, :3].copy()
    x[:, ax] += F * p[:, 3 + ax]
    x %= L
    x = x[:, [(ax + 1) % 3, (ax + 2) % 3, ax]]
    s = np.array([(1 + eps) ** (-1 / 3)] * 2 + [(1 + eps) ** (2 / 3)])
    return x * s, L * s
