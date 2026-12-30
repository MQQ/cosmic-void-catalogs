"""AP and growth errors for voids found in four ways, all on the same runs. After ap_runs.py, spaces.py and ap_undone.py. GMIN=8 spaces_ap.py uses galaxy pairs from 8 Mpc/h.
z: voids found in redshift space. r: in real space (the velocities known exactly). p: after a realistic reconstruction, galaxies left in redshift space. q: voids and galaxies both after it.
Table 1: the errors, and how far the fitted stretch moves when the mocks lack the random motions of satellites. Table 2: the errors when the strength of those motions is fitted too.
"""

import ap_table as A
import numpy as np
import os
from ap_table import *

i = [j for j, f in enumerate(files) if all(os.path.exists(d + os.path.basename(f)) for d in (SPACE, UNDO))]
A.R = [R[j] for j in i]
A.U = U[i]
A.US = sorted(set(A.U))
print(
    len(i),
    'of them have all four; per cent errors for one box of 1.07 (Gpc/h)^3 seen along one direction, 3 size bins'
    + (', without s < %g' % SMIN if SMIN else ''),
)
for r_, j in zip(A.R, i):
    for d in (SPACE, UNDO):
        r_.z.update(
            {k: v for k, v in np.load(d + os.path.basename(files[j])).items() if k[-2:] in ('|p', '|n')}
        )
S3 = [T1, e(2), (0, 0, 0, 1, 1)]
KS = ('vide', 'videC', 'grid', 'own', 'own0.6', 'exodus')
SAT = dict(z=('ss', 'zz'), r=('rs', 'rz'), p=('p|sat', 'p|base'), q=('q|sat', 'q|base'))


def sat(k, mode, sels):
    """what the satellites add to the data, for every run"""
    a, b = ('z|sat', 'z|base') if k == 'gal' else SAT[mode]
    c = gcut if k == 'gal' else vcut
    return np.nan_to_num(
        np.array(
            [
                np.concatenate([(r_.get(f'{k}|{a}', w)[0] - r_.get(f'{k}|{b}', w)[0])[c] for w in sels])
                for r_ in A.R
            ]
        )
    )


def shift(Xb, d):
    X, bad = Xb
    Ci = inv(cov(X), bad)
    DU = A.byU([x[1] for x in X], A.US)
    K = np.linalg.solve(cross(DU, Ci, DU), np.mean(DU, 0) @ Ci)
    s_ = 100 * d @ K[0]
    return s_.mean(), s_.std(ddof=1) / len(s_) ** 0.5


def withsat(k, sels):
    X, bad = A.data(k, 'z', sels)
    return [(x[0], np.vstack([x[1], d]), None, None) for x, d in zip(X, sat(k, 'z', sels))], bad


def join(a, b):
    """galaxy pairs and voids together: stretch, growth, size and satellites shared, amplitudes separate"""
    (a, ba), (b, bb) = a, b
    o = []
    for x, y in zip(a, b):
        p, q = x[1], y[1]
        n, m = p.shape[1], q.shape[1]
        Z = np.zeros((len(p) + len(q) - 4, n + m))
        Z[:3, :n] = p[:3]
        Z[:3, n:] = q[:3]
        Z[3 : len(p) - 1, :n] = p[3:-1]
        Z[len(p) - 1 : -1, n:] = q[3:-1]
        Z[-1, :n] = p[-1]
        Z[-1, n:] = q[-1]
        o.append((np.concatenate([x[0], y[0]], 1), Z, None, None))
    return o, np.r_[ba, bb]


def errs(Yb):
    """satellites known, known to 20 per cent, free"""
    Y, bad = Yb
    Ci = inv(cov(Y), bad)
    DU = A.byU([y[1] for y in Y], A.US)
    m = len(A.US)
    o = []

    def f(idx, prior):
        F = cross([DU[j] for j in idx], Ci, [DU[j] for j in idx]).copy()
        if prior:
            F[-1, -1] += prior**-2
        try:
            V = np.diag(np.linalg.inv(F))[:2]
            return 100 * np.sqrt(np.where(V > 0, V, np.nan))
        except np.linalg.LinAlgError:
            return np.full(2, np.nan)

    for pr in (1e-6, 0.2, None):
        J = np.array([f([j for j in range(m) if j != q], pr) for q in range(m)])
        o.append((f(range(m), pr), np.sqrt((m - 1) / m * np.nansum((J - np.nanmean(J, 0)) ** 2, 0))))
    return ' | '.join('%6.2f (%.2f) growth %5.1f' % (a[0], s_[0], a[1]) for a, s_ in o)


G = A.data('gal', 'z', [(1,)])
W = dict(z='redshift space', r='real space', p='undone, gal. redshift', q='undone, gal. undone')
print(
    '\n%-22s %-22s %16s %16s | %26s | with galaxy pairs from %g Mpc/h'
    % ('', 'voids found in', 'stretch', 'growth', 'shift by missing satellites', GMIN)
)
for k in KS:
    for mode in 'zrpq':
        X = A.data(k, mode, S3)
        a, ae, _ = A.err(X)
        h = shift(X, sat(k, mode, S3))
        t = ''
        if mode != 'q':
            jz, je, _ = A.err(A.joint(G, X))
            t = 'stretch %.2f (%.2f) growth %.1f' % (100 * jz[0], 100 * je[0], 100 * jz[1])
        print(
            '%-22s %-22s %8.2f (%.2f) %9.1f (%.1f) | %8.2f (%.2f) = %3.1f errors | %s'
            % (
                NAMES[k],
                W[mode],
                100 * a[0],
                100 * ae[0],
                100 * a[1],
                100 * ae[1],
                *h,
                h[0] / (100 * a[0]),
                t,
            ),
            flush=True,
        )
print(
    '\nVOIDS FOUND IN REDSHIFT SPACE, stretch and growth when the effect of satellites is\n%-26s | %-28s | %-28s | %s'
    % ('', 'known', 'known to 20%', 'free')
)
Gs = withsat('gal', [(1,)])
print('%-26s | ' % ('galaxy pairs from %g' % GMIN) + errs(Gs))
for k in KS:
    X = withsat(k, S3)
    print(
        '%-26s | ' % NAMES[k] + errs(X) + '\n%-26s | ' % '   with galaxy pairs' + errs(join(Gs, X)),
        flush=True,
    )
