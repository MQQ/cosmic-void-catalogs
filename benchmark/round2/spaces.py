"""In which space should the voids be found? spaces.py <universe> <line of sight 0-2> [b for the bright galaxies]
Every finder searches the same galaxies four times:
  r  at their true places (real space)
  z  where their redshifts put them (redshift space)
  p  after the redshift distortions were undone (reconstruction)
  s  in redshift space, with the fast random motions of satellites added to 12% of the galaxies
For voids found in one space and galaxies seen in another it stores the shape of the stack, measured as in arXiv:1602.06306, and the pair sums of ap_runs.py.
"""

import sys
import os
import time
import numpy as np
import numba as nb
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import lib
from paths import *
from ap_runs import exodus, ranks, RANK, NR, SM, NB

L = 1024.0
Ls = np.array([L] * 3)
GROWTH, BIAS, RS = (
    0.758,
    dict(g=2.01, b=1.46),
    15.0,
)  # growth rate at z = 0.5, galaxy bias, smoothing of the reconstruction (DESI's choice, arXiv:2404.03000)
SAT, SIGMA = 0.12, 5.0  # share of satellites, and their extra scatter in Mpc/h (440 km/s at z = 0.5)
E = np.exp(np.linspace(-0.5, 0.5, 101))  # trial axis ratios


@nb.njit(cache=True, fastmath=True)
def _moments(c, lab, nlab, a, x, start, Ls, ng, E):
    """sums of z^2 and x^2 + y^2 over the galaxies inside ellipsoids of axis ratio E and the volume of a sphere of radius a, in units of a"""
    S = np.zeros((nlab, len(E), 2))
    p, q = E ** (2 / 3), E ** (-4 / 3)
    far = max(E.max() ** (2 / 3), E.min() ** (-1 / 3))
    K = np.empty(3, np.int64)
    for i in range(len(c)):
        i0, i1, i2 = int(c[i, 0] / Ls[0] * ng[0]), int(c[i, 1] / Ls[1] * ng[1]), int(c[i, 2] / Ls[2] * ng[2])
        rm = far * a[i]
        v = 1 / a[i] ** 2
        for d in range(3):
            K[d] = int(np.ceil(rm / (Ls[d] / ng[d])))
        for A in range(-K[0], K[0] + 1):
            for B in range(-K[1], K[1] + 1):
                for D in range(-K[2], K[2] + 1):
                    h = (((i0 + A) % ng[0]) * ng[1] + (i1 + B) % ng[1]) * ng[2] + (i2 + D) % ng[2]
                    for j in range(start[h], start[h + 1]):
                        dx = x[j, 0] - c[i, 0]
                        dy = x[j, 1] - c[i, 1]
                        dz = x[j, 2] - c[i, 2]
                        dx -= Ls[0] * np.round(dx / Ls[0])
                        dy -= Ls[1] * np.round(dy / Ls[1])
                        dz -= Ls[2] * np.round(dz / Ls[2])
                        w = dz * dz * v
                        u = (dx * dx + dy * dy) * v
                        if w + u > far * far:
                            continue
                        for k in range(len(E)):
                            if u * p[k] + w * q[k] < 1:
                                S[lab[i], k, 0] += w
                                S[lab[i], k, 1] += u
    return S


@nb.njit(cache=True, fastmath=True)
def _drift(c, r, x, u, start, Ls, ng):
    """mean displacement u of the galaxies within r of each centre"""
    o = np.zeros(len(c))
    K = int(np.ceil(r / (Ls[0] / ng[0])))
    for i in range(len(c)):
        i0, i1, i2 = int(c[i, 0] / Ls[0] * ng[0]), int(c[i, 1] / Ls[1] * ng[1]), int(c[i, 2] / Ls[2] * ng[2])
        s = 0.0
        m = 0
        for A in range(-K, K + 1):
            for B in range(-K, K + 1):
                for D in range(-K, K + 1):
                    h = (((i0 + A) % ng[0]) * ng[1] + (i1 + B) % ng[1]) * ng[2] + (i2 + D) % ng[2]
                    for j in range(start[h], start[h + 1]):
                        dx = x[j, 0] - c[i, 0]
                        dy = x[j, 1] - c[i, 1]
                        dz = x[j, 2] - c[i, 2]
                        dx -= Ls[0] * np.round(dx / Ls[0])
                        dy -= Ls[1] * np.round(dy / Ls[1])
                        dz -= Ls[2] * np.round(dz / Ls[2])
                        if dx * dx + dy * dy + dz * dz < r * r:
                            s += u[j]
                            m += 1
        if m:
            o[i] = s / m
    return o


def undo(x, Ls=Ls, f=GROWTH, b=BIAS['g'], rs=RS, n=256):
    """displacement along the line of sight from linear theory (Zel'dovich), from the galaxies in redshift space alone"""
    d = lib.smooth(lib.contrast(x, Ls, (n,) * 3), Ls, rs)
    kz = np.fft.rfftfreq(n, Ls[2] / n) * 2 * np.pi
    k2 = lib.ksq((n,) * 3, Ls)
    k2[0, 0, 0] = 1
    D = np.fft.rfftn(d)
    D = D / (b + f * kz**2 / k2) * f * 1j * kz / k2
    D[0, 0, 0] = 0
    D[:, :, -1] = 0
    return map_coordinates(
        np.fft.irfftn(D, s=(n,) * 3), (np.mod(x, Ls) / (Ls / n) - 0.5).T, order=1, mode='grid-wrap'
    )


def satellites(u, ax, r, z):
    """the galaxies in redshift space with extra scatter along the line of sight for a share SAT of them, picked more often where matter is dense"""
    m4 = np.transpose(np.load(f'{UNI}{u}_d4.npy').astype('f8'), ((ax + 1) % 3, (ax + 2) % 3, ax))
    q = np.random.default_rng(11)
    P = np.clip(1 + at(m4, r), 0, 10)
    hit = q.random(len(P)) < SAT * P / P.mean()
    s = z.copy()
    s[hit, 2] = (s[hit, 2] + SIGMA * q.standard_normal(hit.sum())) % L
    return s, hit, m4


def at(g, c):
    return map_coordinates(g, (np.mod(c, L) / (L / g.shape[0]) - 0.5).T, order=1, mode='grid-wrap')


def find(x):
    o = {}
    g, _ = lib.gridws(x, Ls, node=True)
    o['grid'] = (g['vox'], g['R'])
    for s, k in ((1.0, 'own'), (0.6, 'own0.6')):
        g, _ = lib.gridws(x, Ls, sig=s, cell=0.5 * s, full=True)
        o[k] = (g['par'], g['Rc'])
    o['exodus'] = exodus(x, Ls)
    v = lib.vide(x, Ls, ridge=True)
    o['vide'] = (v['macro'], v['R'])
    o['videC'] = (v['circ'], v['R'])
    # the cuts of arXiv:1602.06306: 30 to 100 Mpc/h, core below half the mean density, 2 sigma against random points (Neyrinck 2008, eq. 1)
    r = v['ridge'] - 1
    m = (v['R'] > 30) & (v['R'] < 100) & (v['dcore'] < 0.5) & (np.exp(-5.12 * r - 0.8 * r**2.8) < 0.0455)
    o['boss'] = (v['macro'][m], v['R'][m])
    return o


def main(u, ax, s='g'):
    fn = f'{SPACE}{u}_{ax}.npz' if s == 'g' else f'{SPACE}bright/{u}_{ax}.npz'
    if os.path.exists(fn):
        return
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    t0 = time.time()
    out = {}
    f = f'{UNI}{u}_{s}1.f32'
    X = {'r': lib.galaxies(f, ax, 0.0)[0], 'z': lib.galaxies(f, ax, 1.0)[0]}
    w = lambda d: d - L * np.round(d / L)
    uz = w(X['z'][:, 2] - X['r'][:, 2])
    ur = undo(X['z'], b=BIAS[s])
    X['p'] = X['z'].copy()
    X['p'][:, 2] = (X['p'][:, 2] - ur) % L
    X['s'], hit, m4 = satellites(u, ax, X['r'], X['z'])
    out['recon'] = np.array([np.corrcoef(uz, ur)[0, 1], uz.std(), (uz - ur).std(), hit.mean()])
    T = {k: lib.Tracer(x, Ls) for k, x in X.items()}
    V = {k: find(x) for k, x in X.items()}
    t20 = lib.smooth(m4, Ls, 20.0, 'tophat')
    cut = np.quantile(at(t20, np.random.default_rng(3).random((200000, 3)) * L), 0.1)

    def store(key, c, R, k, T_):
        rk = ranks(k, R)
        c = np.mod(c, L)
        c[c >= L] = 0
        for nm, a in (('own', 0.7 * R), ('20', np.full(len(R), 20.0))):
            out[f'{key}|S{nm}'] = _moments(c, rk, NR, a, T_.x, T_.start, T_.Ls, T_.ng, E)
        lab = rk * 64 + lib.subbox(c, Ls)
        out[key + '|p'] = T_.count(c, lab, NR * 64, SM, NB).reshape(NR, 64, NB, 2).astype('f4')
        out[key + '|n'] = np.bincount(lab, minlength=NR * 64).reshape(NR, 64)

    for k in V['r']:
        for a, b in ('rr', 'rz', 'zz', 'pp', 'pz', 'ss', 'rs'):
            store(f'{k}|{a}{b}', *V[a][k], k, T[b])
        c, R = V['z'][k]
        store(f'{k}|zr0', c, R, k, T['r'])  # voids of redshift space among the galaxies of real space
        d = _drift(np.mod(c, L) % L, 30.0, T['z'].x, uz[T['z'].order], T['z'].start, Ls, T['z'].ng)
        store(
            f'{k}|zr', c - np.c_[0 * d, 0 * d, d], R, k, T['r']
        )  # the same, moved back with the galaxies around them
        top = {a: V[a][k][0][np.argsort(-V[a][k][1], kind='stable')] for a in V}
        near = lambda a, b: np.mean(
            cKDTree(np.mod(b[:2000], L) % L, boxsize=L).query(np.mod(a[:1000], L) % L)[0] < 15
        )
        out[k + '|again'] = np.array([near(top[a], top[b]) for a, b in ('zr', 'rz', 'pr', 'rp', 'sz')])
        out[k + '|empty'] = np.array([np.mean(at(t20, top[a][:1000]) < cut) for a in 'rzps'])
        out[k + '|N'] = np.array([len(top[a]) for a in 'rzps'])
    if s == 'g':  # galaxy pairs with the satellites, for spaces_ap.py
        t = T['s']
        c = t.x[np.random.default_rng(5).random(len(t.x)) < 0.5]
        lab = lib.subbox(c, Ls)
        out['gal|z|sat|p'] = t.count(c, lab, 64, SM, NB).reshape(1, 64, NB, 2).astype('f4')
        out['gal|z|sat|n'] = np.bincount(lab, minlength=64).reshape(1, 64)
    np.savez_compressed(fn, **out)
    print(u, ax, s, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:4])
