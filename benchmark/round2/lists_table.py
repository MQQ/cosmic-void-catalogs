"""Found again, truly empty and stacking power, each finder ranked by its own radius and by one common score."""

import sys
import glob
import os
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import j1
from paths import *

O = LISTS
L = 1024.0
N = 256
k = np.fft.fftfreq(N, L / N) * 2 * np.pi
kz = np.fft.rfftfreq(N, L / N) * 2 * np.pi
K = np.sqrt(k[:, None] ** 2 + kz**2)
q = K * 15.0
q[0, 0] = 1
W = 2 * j1(q) / q
W[0, 0] = 1


def feats(a):
    G = a[:, 5:9]
    return np.c_[np.ones(len(a)), G, G**2]


def dedup(c, d=15.0):
    """drop a void if a better ranked one lies within d; c sorted best first"""
    t = cKDTree(np.mod(c, L), boxsize=L)
    keep = np.ones(len(c), bool)
    for i, nb in enumerate(t.query_ball_point(np.mod(c, L), d)):
        if keep[i]:
            for j in nb:
                if j > i:
                    keep[j] = False
    return keep


def again(A, B, d=15.0):
    return np.isfinite(cKDTree(np.mod(B, L), boxsize=L).query(np.mod(A, L), distance_upper_bound=d)[0]).mean()


def power(c, w, M):
    ij = np.floor(np.mod(c[:, :2], L) / (L / N)).astype(int) % N
    m = np.zeros((N, N))
    np.add.at(m, (ij[:, 0], ij[:, 1]), w)
    m -= m.mean()
    m = np.fft.irfft2(np.fft.rfft2(m) * W, s=(N, N))
    M = M - M.mean()
    return -(m * M).sum() / np.sqrt((m**2).sum() * (M**2).sum())


def score_model(files, sp, names):
    X = []
    Y = []
    for f in files:
        z = np.load(f)
        for n in names:
            for a in (1, 2):
                if f'{n}|{sp}{a}' in z.files:
                    d = z[f'{n}|{sp}{a}'].astype('f8')
                    X.append(feats(d))
                    Y.append(d[:, 10])
    X, Y = np.concatenate(X), np.concatenate(Y)
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def table(files, sp, names, top=1000):
    half = len(files) // 2
    b = [score_model(files[half:] or files, sp, names), score_model(files[:half] or files, sp, names)]
    R = {n: [] for n in names}
    for i, f in enumerate(files):
        z = np.load(f)
        be = b[0] if i < max(half, 1) else b[1]
        q10 = z['q20'][1]
        for n in names:
            r = []
            D = {}
            for a in (1, 2):
                d = z[f'{n}|{sp}{a}'].astype('f8')
                D[a] = (d, -(feats(d) @ be))
            for by in ('R', 'S'):
                S = {}
                for a in (1, 2):
                    d, s = D[a]
                    o = np.argsort(-(d[:, 3] if by == 'R' else s), kind='stable')[:9000]
                    o = o[dedup(d[o, :3])]
                    S[a] = d[o]
                r += [
                    np.mean(
                        [
                            again(S[1][:top, :3], S[2][: 2 * top, :3]),
                            again(S[2][:top, :3], S[1][: 2 * top, :3]),
                        ]
                    ),
                    np.mean([(S[a][:top, 10] < q10).mean() for a in (1, 2)]),
                ]
            pw = []
            for a in (1, 2):
                d, s = D[a]
                o = np.argsort(-s)[:2000]
                pw.append(
                    [
                        power(d, np.ones(len(d)), z['mat']),
                        power(d[o], np.ones(len(o)), z['mat']),
                        power(d, np.clip(s, 0, None), z['mat']),
                        len(d),
                    ]
                )
            R[n].append(r + list(np.mean(pw, 0)))
    return {n: np.array(v) for n, v in R.items()}


if __name__ == '__main__':
    g = sys.argv[1]
    files = sorted(glob.glob(O + f'*_{g}.npz'))
    z = np.load(files[0])
    names = [
        n
        for n in (
            'vide',
            'videC',
            'grid',
            'gridB',
            'own',
            'ownf',
            'own0.6',
            'own0.8',
            'own1.3',
            'exodus',
            'slice',
        )
        if f'{n}|r1' in z.files
    ]
    print(len(files), 'universes')
    for sp in ('r', 'z'):
        T = table(files, sp, names)
        print({'r': 'REAL SPACE', 'z': 'REDSHIFT SPACE'}[sp])
        print(
            '%-8s %7s | %-27s | %-27s | %-26s'
            % (
                'finder',
                'voids',
                'own radius: again, empty',
                'common score: again, empty',
                'stacking: equal, best 2000, weighted',
            )
        )
        for n, v in T.items():
            m = v.mean(0)
            e = v.std(0) / max(1, len(v) - 1) ** 0.5
            print(
                '%-8s %7.0f | %.3f(%2.0f) %.3f(%2.0f)          | %.3f(%2.0f) %.3f(%2.0f)          | %.3f %.3f %.3f(%2.0f)'
                % (
                    n,
                    m[7],
                    m[0],
                    1e3 * e[0],
                    m[1],
                    1e3 * e[1],
                    m[2],
                    1e3 * e[2],
                    m[3],
                    1e3 * e[3],
                    m[4],
                    m[5],
                    m[6],
                    1e3 * e[6],
                )
            )
        gm = [
            np.mean(
                [
                    -(lambda a, M: (a * M).sum() / np.sqrt((a**2).sum() * (M**2).sum()))(
                        z_[f'galmap|{sp}{a}'] - z_[f'galmap|{sp}{a}'].mean(), z_['mat'] - z_['mat'].mean()
                    )
                    for a in (1, 2)
                ]
            )
            for z_ in map(np.load, files)
        ]
        print('the projected galaxy map itself: %.3f' % -np.mean(gm))
