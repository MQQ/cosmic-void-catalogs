"""Metrics on res/*.npy. usage: met.py finder[:variant] ..."""

from root import *
import numpy as np
import json
from scipy.spatial import cKDTree as T
import numba as nb

L = 1024.0
H = ROOT + '/benchmark/'
R = H + 'res/'


def ld(f, c):
    p = f'{R}{f}__{c}.npy'
    return np.load(p).astype('f8') if os.path.exists(p) else None


VAR = {'vide': (0, 3), 'videC': (6, 3), 'voxel': (0, 3), 'voxelB': (5, 3)}


def cat(name, case, N=None):
    """centres, R sorted by R desc. name may be finder variant"""
    base = {'videC': 'vide', 'voxelB': 'voxel'}.get(name, name)
    a = ld(base, case)
    if a is None:
        return None
    c0 = VAR.get(name, (0, 3))[0]
    o = np.argsort(-a[:, 3], kind='stable')
    if N:
        o = o[:N]
    return np.c_[a[o, c0 : c0 + 3] % L, a[o, 3]]


def gal(pre, g):
    p = np.fromfile(f'{H}{pre}_{g}.f32', 'f4').reshape(-1, 6).astype('f8')
    return p


@nb.njit(parallel=False, fastmath=True)
def pairs(c, x, L, head, nxt, ng, rmax, nbin, perz):
    n = len(c)
    cnt = np.zeros((n, nbin))
    l2 = np.zeros((n, nbin))
    w = L / ng
    k = int(np.ceil(rmax / w))
    for i in range(n):
        ic = [int(c[i, 0] / w) % ng, int(c[i, 1] / w) % ng, int(c[i, 2] / w) % ng]
        for a in range(-k, k + 1):
            for b in range(-k, k + 1):
                for d in range(-k, k + 1):
                    q = ic[2] + d
                    if not perz and (q < 0 or q >= ng):
                        continue
                    j = head[((ic[0] + a) % ng) * ng * ng + ((ic[1] + b) % ng) * ng + (q % ng)]
                    while j >= 0:
                        dx = x[j, 0] - c[i, 0]
                        dy = x[j, 1] - c[i, 1]
                        dz = x[j, 2] - c[i, 2]
                        dx -= L * np.round(dx / L)
                        dy -= L * np.round(dy / L)
                        if perz:
                            dz -= L * np.round(dz / L)
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 < rmax * rmax and r2 > 1e-12:
                            r = np.sqrt(r2)
                            m = int(r / rmax * nbin)
                            mu2 = dz * dz / r2
                            cnt[i, m] += 1
                            l2[i, m] += 1.5 * mu2 - 0.5
                        j = nxt[j]
    return cnt, l2


@nb.njit
def link(x, L, ng):
    head = -np.ones(ng**3, np.int64)
    nxt = -np.ones(len(x), np.int64)
    w = L / ng
    for j in range(len(x)):
        h = (int(x[j, 0] / w) % ng) * ng * ng + (int(x[j, 1] / w) % ng) * ng + (int(x[j, 2] / w) % ng)
        nxt[j] = head[h]
        head[h] = j
    return head, nxt


RM = 100.0
NB = 20
rb = np.arange(NB + 1) * RM / NB
VS = 4 / 3 * np.pi * np.diff(rb**3)


class Gal:
    def __init__(s, x):
        s.x = x % L
        s.ng = 48
        s.h, s.n = link(s.x, L, s.ng)
        s.nb = len(x) / L**3

    def mult(s, c, perz=True, nb=None):
        a, b = pairs(c[:, :3].astype('f8'), s.x, L, s.h, s.n, s.ng, RM, NB, perz)
        n = nb or s.nb
        return a / (n * VS) - 1, 5 * b / (n * VS)


_f = {}


def dm(pre, Rt):
    """matter contrast in a tophat sphere, 4 Mpc/h cells"""
    if (pre, Rt) in _f:
        return _f[pre, Rt]
    p = f'{H}w/dm_{pre}_{Rt}.npy'
    if not os.path.exists(p):
        r = np.memmap(f'{H}{pre}_rho.f32', 'f4', 'r', shape=(512,) * 3)
        d = np.zeros((256,) * 3, 'f4')
        for i in range(256):
            s = r[2 * i] + r[2 * i + 1]
            d[i] = (s[::2, ::2] + s[1::2, ::2] + s[::2, 1::2] + s[1::2, 1::2]) / 8
        d = d / d.mean() - 1
        import scipy.fft as F

        k = np.fft.fftfreq(256, L / 256) * 2 * np.pi
        kz = np.fft.rfftfreq(256, L / 256) * 2 * np.pi
        q = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz**2) * Rt
        q[0, 0, 0] = 1
        W = 3 * (np.sin(q) - q * np.cos(q)) / q**3
        W[0, 0, 0] = 1
        d = F.irfftn(F.rfftn(d) * W, s=(256,) * 3).astype('f4')
        np.save(p, d)
    _f[pre, Rt] = np.load(p)
    return _f[pre, Rt]


def at(f, c):
    n = len(f)
    i = np.floor(c[:, :3] % L / (L / n)).astype(int) % n
    return f[i[:, 0], i[:, 1], i[:, 2]]


def match(A, B, d):
    q = T(B[:, :3] % L, boxsize=L).query(A[:, :3] % L, distance_upper_bound=d)[0]
    return np.isfinite(q)
