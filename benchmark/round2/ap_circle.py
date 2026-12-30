"""The circle in the AP test: the voids depend on the assumed cosmology that the test is meant to correct. ap_circle.py, after ap_runs.py and ap_undone.py.
Prints, for each finder: 1 what three analyses make of the same voids, 2 how much signal survives at each distance, 3 how wrong a "round" stack is, 4 where the information sits.
"""

import os
import glob
import numpy as np
import ap_table as F
from ap_read import *
from paths import UNDO
from scipy.special import spherical_jn

T1, e = F.T1, F.e
BIN3 = [T1, e(2), (0, 0, 0, 1, 1)]
NM = {
    'vide': 'VIDE',
    'videC': 'VIDE, emptiest point',
    'grid': 'REVOLVER grid',
    'own': 'ours, large voids',
    'own0.6': 'ours, small voids',
    'exodus': 'spheres (exodus)',
    'split': 'density split, emptiest fifth',
}
jack = lambda J: 63 / 64 * (J - J.mean(0)).T @ (J - J.mean(0))


def methods(k, sels):
    """each universe is analysed with what the other 23 teach. The map is wrong by -5, 0 or +5 per cent"""
    rows = []
    for r in F.R:
        B, J, D, I = zip(
            *[(b, j, d, d[0] if i is None else i) for b, j, C, d, i in (vec(r, k, 'z', w) for w in sels)]
        )
        m, q = len(sels), D[0].shape[1]
        A = np.zeros((3 + m, m * q))
        for i, d in enumerate(D):
            A[:3, i * q : (i + 1) * q] = d[:3]
            A[3 + i, i * q : (i + 1) * q] = d[3]
        S = [np.concatenate([r.get(f'{k}|z|{nm}', w)[0] for w in sels]) for nm in ('e-', 'base', 'e+')]
        rows.append((np.concatenate(J, 1), np.nan_to_num(A), np.nan_to_num(np.concatenate(I)), S))
    keep = np.any([np.abs(x[1]).sum(1) > 0 for x in rows], 0)
    bad = ~np.all([np.isfinite(x[0]).all(0) & (x[0].std(0) > 0) & np.isfinite(x[3]).all(0) for x in rows], 0)
    cl = lambda v: np.where(bad, 0, np.nan_to_num(v))
    Ci = F.inv(np.mean([jack(x[0]) for x in rows], 0), bad)
    once, mock, again, claim = [], [], [], []
    for u in F.US:
        tr, te = [x for x, w in zip(rows, F.U) if w != u], [x for x, w in zip(rows, F.U) if w == u]
        b0, D, I = (
            np.mean([cl(x[3][1]) for x in tr], 0),
            cl(np.mean([x[1][keep] for x in tr], 0)),
            cl(np.mean([x[2] for x in tr], 0)),
        )
        K = []
        for d in (I, D[0]):
            M = D.copy()
            M[0] = d
            V = np.linalg.inv(M @ Ci @ M.T)
            K.append((V @ M @ Ci)[0])
            claim.append(V[0, 0] ** 0.5)
        for x in te:
            t, m = ([k_ @ (cl(q) - b0) for q in x[3]] for k_ in K)
            once.append(t)
            mock.append(m)
            again.append(
                -t[1] / ((t[2] - t[0]) / 0.1) if t[2] > t[0] else np.nan
            )  # the map in which the textbook formula sees no stretch
    once, mock, again, claim = (
        100 * np.array(once),
        100 * np.array(mock),
        100 * np.array(again),
        100 * np.array(claim).reshape(-1, 2).mean(0),
    )
    got = lambda a: (a[:, 2] - a[:, 0]).mean() / 2
    return (
        got(once),
        claim[0],
        np.nanmean(again),
        np.nanstd(again, ddof=1),
        np.diff(np.nanpercentile(again, [16, 84]))[0] / 2,
        got(mock),
        mock[:, 1].std(ddof=1),
    )


def survives(k, w):
    """quadrupole's change with the stretch when the finder runs again, and when the voids move like galaxies"""
    d = lambda m: np.mean(
        [(r.get(f'{k}|{m}|e+', w)[0] - r.get(f'{k}|{m}|e-', w)[0])[NB:] for r in F.R], 0
    ) / (2 * E)
    return d('z'), d('i')


def theory(Rs, b=2.0, n=3.6e-4, f=0.758):
    """the same two for a Gaussian field: the smoothing and the noise stay round in the assumed map, only the clustering is stretched. z = 0.5"""
    Om, Ob, h = 0.3111, 0.0490, 0.6766
    k = np.exp(np.linspace(np.log(1e-4), np.log(20), 20000))
    dl = np.log(k[1] / k[0])
    om, ob, th = Om * h * h, Ob * h * h, 2.7255 / 2.7
    s_ = 44.5 * np.log(9.83 / om) / np.sqrt(1 + 10 * ob**0.75)
    al = 1 - 0.328 * np.log(431 * om) * Ob / Om + 0.38 * np.log(22.3 * om) * (Ob / Om) ** 2
    q = k * th * th / (Om * h * (al + (1 - al) / (1 + (0.43 * k * h * s_) ** 4)))
    L = np.log(2 * np.e + 1.8 * q)
    P = k**0.9665 * (L / (L + (14.2 + 731 / (1 + 62.5 * q)) * q * q)) ** 2
    x = 8 * k
    P *= 0.624**2 / (np.sum(P * (3 * (np.sin(x) - x * np.cos(x)) / x**3) ** 2 * k**3) / (2 * np.pi**2) * dl)
    B = f / b
    Pg = b * b * (1 + 2 * B / 3 + B * B / 5) * P
    W = np.exp(-0.5 * (k * Rs) ** 2)
    D = lambda y: np.gradient(y, np.log(k))
    Q = lambda y, r: np.sum(k**3 * y * spherical_jn(2, k * r))
    T = (Pg + 1 / n) * W
    return (
        np.array([Q(D(Pg) * W, r) / Q(D(T), r) for r in s]),
        -np.sum(k**5 * D(Pg) * W) / np.sum(k**5 * T) / 5,
    )


def roundness(R, k, mode):
    """the stretch for which the quadrupole vanishes, minus the truth"""
    X = [
        [
            np.concatenate(v, -1)
            for v in zip(
                *[
                    (
                        r.get(f'{k}|{mode}|base', w)[0][NB:],
                        r.get(f'{k}|{mode}|base', w)[1][:, NB:],
                        (r.get(f'{k}|{mode}|e+', w)[0] - r.get(f'{k}|{mode}|e-', w)[0])[NB:] / (2 * E),
                    )
                    for w in BIN3
                ]
            )
        ]
        for r in R
    ]
    ok = np.all([np.isfinite(b) & np.isfinite(d) & (j.std(0) > 0) for b, j, d in X], 0)
    cl = lambda v: np.where(ok, np.nan_to_num(v), 0)
    Ci = F.inv(np.mean([jack(x[1]) for x in X], 0), ~ok)
    d = np.mean([cl(x[2]) for x in X], 0)
    v = 100 * np.array([d @ Ci @ cl(x[0]) for x in X]) / (d @ Ci @ d)
    return v.mean(), v.std(ddof=1)


if __name__ == '__main__':
    np.set_printoptions(linewidth=200, precision=2, suppress=True)
    print(
        len(F.R),
        'runs from',
        len(F.US),
        'universes. Voids found in redshift space, 3 size bins, errors for one cube of 1.07 (Gpc/h)^3',
    )
    print(
        '\n1  THE MAP IS WRONG BY 5 PER CENT. What each analysis finds, and its error in per cent\n%-24s | textbook formula, once  | textbook formula, repeated until it settles | mocks through the same finder'
        % ''
    )
    for k in ('vide', 'videC', 'grid', 'own', 'own0.6', 'exodus'):
        r = methods(k, BIN3)
        print(
            '%-24s | finds %4.2f, claims %4.2f | finds the truth, off by %5.2f, error %4.2f (middle 68%%: %4.2f) | finds %4.2f, error %4.2f'
            % ((NM[k],) + r),
            flush=True,
        )
    r = methods('gal', [(1,)])
    print(
        '%-24s | no finder, so nothing is lost: finds %.2f, error %.2f'
        % ('galaxy pairs, 0 to 120', r[5], r[6])
    )
    print(
        '\n2  CHANGE OF THE QUADRUPOLE WITH THE STRETCH, by distance from the centre in Mpc/h: finder run again, over voids moved like galaxies\n%-34s'
        % 'distance',
        s,
    )
    for k in ('vide', 'grid', 'own', 'own0.6', 'split'):
        a, t = survives(k, e(0) if k == 'split' else F.AL)
        print('%-34s' % (NM[k] + ', textbook'), t)
        print('%-34s' % '   finder run again', a)
        print('%-34s' % '   share', np.where(np.abs(t) > 0.015, a / t, np.nan))
    for nm, R in (('linear theory, one spacing', 14.06), ('linear theory, 0.6 of a spacing', 8.43)):
        c, r0 = theory(R)
        print('%-34s' % nm, c, ' at the centre %.2f' % r0)
    files = [f for f in sorted(glob.glob(O + 'U*_2.npz')) if os.path.exists(UNDO + os.path.basename(f))]
    R2 = [Run(f) for f in files]
    for r, f in zip(R2, files):
        r.z.update(np.load(UNDO + os.path.basename(f)))
    print(
        '\n3  IF THE STACK WERE SIMPLY REQUIRED TO BE ROUND, the stretch would be wrong by (per cent, with the scatter of one cube, %d runs)'
        % len(R2)
    )
    for k in ('vide', 'videC', 'grid', 'own', 'own0.6', 'exodus'):
        print(
            '%-24s | in redshift space %6.1f (%.1f) | after undoing the distortions %6.1f (%.1f)'
            % ((NM[k],) + roundness(R2, k, 'z') + roundness(R2, k, 'q'))
        )
    print('\n4  ERROR ON THE STRETCH FROM PART OF THE DISTANCES, per cent')
    for k, lim in (('vide', 24), ('grid', 24), ('own', 24), ('own0.6', 16), ('exodus', 16)):
        t = '%-24s' % NM[k]
        for nm, c in (
            ('all', s > 0),
            ('below %d' % lim, s < lim),
            ('%d to 56' % lim, (s > lim) & (s < 56)),
            ('above 56', s > 56),
        ):
            F.vcut = np.r_[c, c]
            a = F.err(F.data(k, 'z', BIN3))[0][0]
            t += ' | %s: %s' % (nm, '%.2f' % (100 * a) if a < 0.5 else 'none')
        print(t, flush=True)
