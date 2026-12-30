"""The analysis of BOSS voids in arXiv:2007.07895, repeated on the simulations: VIDE's voids larger than 4 r_mean (35 Mpc/h), stacked in units of their radius R in redshift space.
Its model (equation 3.8) takes the shape of the void from the data, by undoing the projection of the stack on the sky, and fits f/b, the stretch and two free amplitudes M and Q.
ap_template.py U101 2 stacks one universe, in maps stretched by -5, 0 and +5 per cent; ap_template.py prints what the fits find.
"""

import sys
import os
import time
import glob
import numpy as np
import numba as nb
import lib
from scipy.interpolate import BSpline
from paths import *

OUT = os.path.join(WORK, 'template') + '/'
E = 0.05
N, NP, W = 18, 60, 3.0
NS = float(os.environ.get('NS', 4))
SMOOTH = float(os.environ.get('SMOOTH', 3e-3))
KEYS = ('again|base', 'again|e-', 'again|e+', 'moved|e-', 'moved|e+')


@nb.njit(cache=True, fastmath=True)
def _stack(c, R, x, start, Ls, ng, N, NP, W):
    """galaxies around every void in N x N bins (across, along the line of sight; 0 to W radii), and in NP bins across for the projection"""
    o = np.zeros((len(c), N, N), np.uint16)
    p = np.zeros((len(c), NP), np.uint16)
    K = np.empty(3, np.int64)
    for i in range(len(c)):
        rm = W * R[i]
        i0, i1, i2 = int(c[i, 0] / Ls[0] * ng[0]), int(c[i, 1] / Ls[1] * ng[1]), int(c[i, 2] / Ls[2] * ng[2])
        for d in range(3):
            K[d] = min(int(np.ceil(rm / (Ls[d] / ng[d]))), (ng[d] - 1) // 2)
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
                        u = np.sqrt(dx * dx + dy * dy) / R[i]
                        v = abs(dz) / R[i]
                        if u < W and v < W:
                            o[i, int(u / W * N), int(v / W * N)] += 1
                            p[i, int(u / W * NP)] += 1
    return o, p


def measure(u, ax):
    fn = f'{OUT}{u}_{ax}.npz'
    if os.path.exists(fn):
        return
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    out = {}
    f = f'{UNI}{u}_g1.f32'
    S = lambda e: np.array([(1 + e) ** (-1 / 3)] * 2 + [(1 + e) ** (2 / 3)])
    base = None
    for nm, e in (('base', 0.0), ('e-', -E), ('e+', E)):
        x, Ls = lib.galaxies(f, ax, 1.0, e)
        T = lib.Tracer(x, Ls)
        v = lib.vide(x, Ls)
        rm = (3 * Ls.prod() / 4 / np.pi / len(x)) ** (1 / 3)
        k = v['R'] > 2.5 * rm
        c, R = v['macro'][k], v['R'][k]

        def put(key, c, R):
            o, p = _stack(np.mod(c, Ls), R, T.x, T.start, T.Ls, T.ng, N, NP, W)
            out.update(
                {key + '|2d': o, key + '|p': p, key + '|R': R / rm, key + '|e': 3 / 4 / np.pi * (R / rm) ** 3}
            )  # e: galaxies expected in a volume R^3

        put('again|' + nm, c, R)
        if nm == 'base':
            base = c, R
        else:
            put('moved|' + nm, base[0] * S(e), base[1])
    np.savez_compressed(fn, **out)
    print(u, ax, len(out['again|base|R']), 'voids', round(time.time() - t0), 's', flush=True)


e2, ep = np.linspace(0, W, N + 1), np.linspace(0, W, NP + 1)
V2 = np.pi * np.outer(np.diff(e2**2), 2 * np.diff(e2))
VP = np.pi * np.diff(ep**2) * 2 * W  # volumes, both signs along the line of sight


def stack(c, p, e):
    x = c.sum(0) / (e.sum() * V2) - 1
    r = (c - (1 + x) * V2 * e[:, None, None]).reshape(len(c), -1) / (e.sum() * V2).ravel()
    return x, p.sum(0) / (e.sum() * VP) - 1, r.T @ r  # stack, projection, noise from void to void


# the profile: a smooth spline that ends at 3.4 R, whose average through a slab of +-3 R gives the projection
KN = np.r_[[0.0] * 4, np.arange(0.2, 3.3, 0.2), [3.4] * 4]
NB_ = len(KN) - 4
rf = np.linspace(0, 5.1, 1531)
BF = np.array(
    [
        np.where(rf < 3.4, BSpline(KN, np.eye(NB_)[i], 3, extrapolate=False)(np.minimum(rf, 3.399999)), 0)
        for i in range(NB_ - 2)
    ]
).T
sp, zf = 0.5 * (ep[1:] + ep[:-1]), (np.arange(300) + 0.5) / 300 * W
PM = np.array([[np.interp(np.hypot(s, zf), rf, b).mean() for b in BF.T] for s in sp])
D2 = np.diff(np.eye(NB_), 2, axis=0)[:, :-2]
I3 = np.concatenate(
    [
        np.zeros((1, BF.shape[1])),
        np.cumsum(
            0.5 * (BF[1:] * rf[1:, None] ** 2 + BF[:-1] * rf[:-1, None] ** 2) * np.diff(rf)[:, None], 0
        ),
    ]
)
BB = np.divide(3 * I3, rf[:, None] ** 3, out=BF.copy(), where=rf[:, None] > 0.02)


def profile(p):
    a = np.linalg.solve(PM.T @ (PM * VP[:, None]) + SMOOTH * VP.mean() * D2.T @ D2, PM.T @ (p * VP))
    return BF @ a, BB @ a  # xi(r) and its average inside r


q = (np.arange(4) + 0.5) / 4
X1 = (e2[:-1, None] + np.diff(e2)[:, None] * q).ravel()
sx, sz = np.meshgrid(X1, X1, indexing='ij')
WX = X1.reshape(N, 4) / X1.reshape(N, 4).sum(1, keepdims=True)


def model(th, t):
    b, eps, M, Q = th
    z = sz / eps
    r = np.hypot(sx, z)
    f = lambda y, r: np.interp(r, rf, y)
    for _ in range(6):
        zr = z / (1 - b * M * f(t[1], r) / 3)
        r = np.hypot(sx, zr)
    x, y = f(t[0], r), f(t[1], r)
    return (
        np.einsum(
            'aibj,ai->ab', (M * (x + b * y / 3 + b * Q * (zr / r) ** 2 * (x - y))).reshape(N, 4, N, 4), WX
        )
        / 4
    )


def fit(x, p, Ci, free, th=(0.4, 1.0, 1.0, 1.0)):
    t = profile(p)
    th = np.array(th, float)
    free = list(free)
    lam = 1e-3
    g = lambda th: (x - model(th, t)).ravel()
    r = g(th)
    c = r @ Ci @ r
    for _ in range(60):
        J = np.array(
            [
                (model(th + 1e-3 * np.eye(4)[i], t) - model(th - 1e-3 * np.eye(4)[i], t)).ravel() / 2e-3
                for i in free
            ]
        ).T
        A = J.T @ Ci @ J
        G = J.T @ Ci @ r
        while True:
            n = th.copy()
            n[free] += np.linalg.solve(A + lam * np.diag(np.diag(A)), G)
            n[1] = np.clip(n[1], 0.5, 2)
            rn = g(n)
            cn = rn @ Ci @ rn
            if cn < c or lam > 1e8:
                break
            lam *= 4
        done = c - cn < 1e-6 * c
        th, r, c, lam = (n, rn, cn, lam / 5) if cn < c else (th, r, c, lam)
        if done:
            break
    return th, c, np.sqrt(np.diag(np.linalg.inv(A)))


def tables():
    files = sorted(glob.glob(OUT + '*.npz'))
    U = np.array([os.path.basename(f)[:4] for f in files])
    US = sorted(set(U))
    n = len(files)
    D = []
    nv = []
    for f in files:
        z = np.load(f)
        D.append(
            {
                k: stack(*(z[f'{k}|{j}'][z[k + '|R'] > NS].astype('f8') for j in ('2d', 'p', 'e')))
                for k in KEYS
            }
        )
        nv.append((z['again|base|R'] > NS).sum())
    print(n, 'runs from', len(US), 'universes, %.0f voids each with R > %g r_mean' % (np.mean(nv), NS))
    C = np.mean([d['again|base'][2] for d in D], 0)
    s_ = np.sqrt(np.diag(C))
    Ci = np.linalg.inv(0.98 * C / np.outer(s_, s_) + 0.02 * np.eye(len(C))) / np.outer(s_, s_)
    mean = lambda k, idx: [np.mean([D[i][k][j] for i in idx], 0) for j in (0, 1)]
    je = lambda a: np.sqrt((len(US) - 1) / len(US) * ((a - a.mean(0)) ** 2).sum(0))
    for nm, free in (
        ('f/b, stretch, M and Q free', (0, 1, 2, 3)),
        ('f/b and stretch free, M = Q = 1', (0, 1)),
    ):
        tot = {k: fit(*mean(k, range(n)), Ci, free) for k in KEYS}
        J = {
            k: np.array(
                [fit(*mean(k, [i for i in range(n) if U[i] != u]), Ci, free, tot[k][0])[0] for u in US]
            )
            for k in KEYS
        }
        one = {
            k: np.array([fit(D[i][k][0], D[i][k][1], Ci, free, tot[k][0])[0][1] for i in range(n)])
            for k in KEYS[:3]
        }
        print('\n' + nm)
        for k in KEYS:
            th, c, er = tot[k]
            print(
                '  %-11s f/b %.3f (%.3f)  stretch %.4f (%.4f)  M %.3f (%.3f)  Q %.3f (%.3f)  error of one cube on the stretch %.4f'
                % (k, *np.c_[th, je(J[k])].ravel(), er[1])
            )
        for w, t in (('moved', 'the voids move with the galaxies'), ('again', 'the finder runs again')):
            r = 50 * (tot[w + '|e+'][0][1] - tot[w + '|e-'][0][1])
            print(
                '  a map wrong by 5.00 per cent is found to be wrong by %.2f (%.2f) if %s'
                % (r, je(50 * (J[w + '|e+'][:, 1] - J[w + '|e-'][:, 1])), t)
            )
        h = lambda a: np.diff(np.nanpercentile(a, [16, 84]))[0] / 2
        print(
            '  one cube at a time: scatter of the stretch %.4f, of its change between the right map and one wrong by 5 per cent %.4f'
            % (
                h(one['again|base']),
                0.5 * (h(one['again|e+'] - one['again|base']) + h(one['again|base'] - one['again|e-'])),
            )
        )


if __name__ == '__main__':
    measure(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else tables()
