"""How much of a stretched map do the voids show? If every void kept its place and moved along with the map, the stack of the galaxies around them would follow the stretch in full. That is the textbook. But the finder searches
the stretched map, and picks the voids that look round there. What it leaves is known from the mocks that were stretched and searched again (growth.py).

    python stretch.py data/v1.0/real/stacks.npz data/cosmology-v1/growth_real.npz

The textbook answer comes from the real survey's own stack: each cell of distance and angle is moved to where it lies in the stretched map. Compared is the squash (quadrupole) of the stack, in steps of 12 Mpc/h out to 96.
"""

import sys
import numpy as np
from stats import DR, NR, NMU

SAMPLES = ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'BOSS2', 'LRG1', 'LRG2', 'LRG+ELG')
EPS = 0.05


def stack(S, n, k):
    """galaxies and expected galaxies around all voids of one list, both caps: arrays (distance, angle)"""
    return [
        sum(
            S['%s_%s_%s_%s' % (n, c, k, a)].astype('f8').sum(0)
            for c in ('NGC', 'SGC')
            if '%s_%s_%s_%s' % (n, c, k, a) in S.files
        )
        for a in 'DR'
    ]


def squash(D, R, step=4, far=8):
    m = (np.arange(NMU) + 0.5) / NMU
    d, r = (q[: step * far].reshape(far, step, -1).sum(1) for q in (D, R))
    return ((d / np.maximum(r, 1e-9) - 1) * 2.5 * (3 * m**2 - 1)).mean(1)


def moved(D, R, eps, sub=12):
    """the same in a map that is stretched by 1 + eps along the line of sight, with every void moving along"""
    out = np.zeros_like(D), np.zeros_like(R)
    u = (np.arange(sub) + 0.5) / sub
    volume = ((np.arange(NR)[:, None] + u) ** 2).sum(1)
    for a in u:
        r = (np.arange(NR) + a)[:, None] * DR
        w = (r / DR) ** 2 / volume[:, None] / sub
        for b in u:
            m = (np.arange(NMU) + b)[None] / NMU
            p, q = r * m * (1 + eps), r * np.sqrt(1 - m**2)
            s = np.hypot(p, q)
            i, j = (s / DR).astype(int), np.minimum((p / s * NMU).astype(int), NMU - 1)
            ok = i < NR
            [np.add.at(y, (i[ok], j[ok]), (x * w)[ok]) for x, y in zip((D, R), out)]
    return out


def textbook(S, n, k, **q):
    D, R = stack(S, n, k)
    return (squash(*moved(D, R, EPS), **q) - squash(*moved(D, R, -EPS), **q)) / 2 / EPS


def share(t, e, s):
    w = s**-2.0
    return (e * t * w).sum() / (t * t * w).sum()  # the part of the pattern t that is in e


if __name__ == '__main__':
    S, G = np.load(sys.argv[1]), np.load(sys.argv[2])
    all_ = {}
    np.set_printoptions(precision=3, suppress=True, linewidth=200, sign=' ')
    for n in SAMPLES:
        T, s = G[n + '|main|answers'][1], G[n + '|main|std']
        for j, k in enumerate(('large', 'small')):
            o = slice(16 * j + 8, 16 * j + 16)
            t = textbook(S, n, k)
            all_[n, k] = share(t, T[o], s[o])
            print(
                '%-8s %s: of the textbook answer to a stretch, %.2f is left. For 5%%, by distance: textbook'
                % (n, k, all_[n, k]),
                EPS * t,
                '| searched again',
                EPS * T[o],
                '| scatter of one survey',
                s[o],
            )
    for k in ('large', 'small'):
        x = np.array([all_[n, k] for n in SAMPLES[2:]])
        print(
            '%s voids, the six samples with galaxies 15 to 19 Mpc/h apart: %.2f to %.2f, mean %.2f ± %.2f'
            % (k, x.min(), x.max(), x.mean(), x.std(ddof=1) / 6**0.5)
        )
    D, R = stack(S, 'LRG2', 'small')
    X = D / R - 1
    r = (np.arange(NR) + 0.5) * DR
    m = (np.arange(NMU) + 0.5) / NMU
    slope = -(
        r[:, None] * m**2 * np.gradient(X, DR, axis=0) + m * (1 - m**2) * np.gradient(X, 1 / NMU, axis=1)
    )
    w = R[:32]
    f = (
        (slope[:32] * w).reshape(8, 4, -1).sum(1) / w.reshape(8, 4, -1).sum(1) * 2.5 * (3 * m**2 - 1)
    ).mean(1)
    print(
        'check of the textbook answer, LRG2 small, from the slopes of the stack instead of moved cells:',
        EPS * f,
    )
