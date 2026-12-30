"""Fisher errors on the AP stretch and on growth from the pair sums of ap_runs.py."""

import sys
import glob
import os
import numpy as np
from paths import *

O = AP
E, D = 0.05, 0.25
SM, NB = 120.0, 15
NG = {}
edge = np.linspace(0, SM, NB + 1)
s = 0.5 * (edge[1:] + edge[:-1])
VS = 4 / 3 * np.pi * np.diff(edge**3)


def xi(P, N, n):
    """P (..., NB, 2), N (...): multipoles stacked as [monopole, quadrupole]"""
    r = P / (N[..., None, None] * n * VS[:, None])
    return np.concatenate([r[..., 0] - 1, 5 * r[..., 1]], -1)


def NGAL(fn):
    return os.path.getsize(UNI + os.path.basename(fn).split('_')[0] + '_g1.f32') // 24


class Run:
    def __init__(s, fn, ngal=None):
        s.z = dict(np.load(fn))
        s.c = {}
        f2 = fn.replace('/ap/', '/ap2/')
        if os.path.exists(f2):
            s.z.update(np.load(f2))
        s.has2 = os.path.exists(f2)
        s.n = NGAL(fn) / 1024.0**3

    def get(s, key, w):
        """w: weight of each rank bin. returns the full measurement and its 64 leave-one-out versions"""
        k = (key, tuple(w))
        if k not in s.c:
            P = s.z[key + '|p'].astype('f8')
            N = s.z[key + '|n'].astype('f8')
            m = len(w)
            w_ = np.asarray(w, float)
            P = np.tensordot(w_, P[:m], 1)
            N = w_ @ N[:m]
            TP, TN = P.sum(0), N.sum()
            s.c[k] = (xi(TP, np.array(TN), s.n), xi(TP - P, TN - N, s.n))
        return s.c[k]


ALL = (1, 1, 1, 1, 1)


def vec(r, k, mode, w):
    """base vector, jackknife covariance, derivatives (stretch, ln f, ln q, amplitude), textbook stretch derivative"""
    g = lambda nm: r.get(f'{k}|{mode}|{nm}', w)
    b, j = g('base')
    C = 63 / 64 * (j - j.mean(0)).T @ (j - j.mean(0))
    de = (g('e+')[0] - g('e-')[0]) / (2 * E)
    df = (g('f+')[0] - g('f-')[0]) / (2 * D)
    dq = np.concatenate([-np.gradient(b[:NB], np.log(s)), -np.gradient(b[NB:], np.log(s))])
    di = None
    if f'{k}|i|e+|p' in r.z:
        di = (r.get(f'{k}|i|e+', w)[0] - r.get(f'{k}|i|e-', w)[0]) / (2 * E)
    return b, j, C, np.stack([de, df, dq, b]), di
