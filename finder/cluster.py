"""How the voids cluster with each other: pairs of voids by distance and by angle to the line of sight, real surveys and mocks.

    python cluster.py /data        -> /data/cluster.npz

Pairs mean something only against voids without clustering but with the shape of the survey. The voids of the other mocks of the same set are just that: each mock lies in a universe of its own, seen through
the same survey. So a mock is compared with the voids of the others, the real survey with those of DESI's EZmocks or of BOSS's Patchy mocks. Voids clear of the edges, both caps.
"""

import sys
import glob
import os
import numpy as np
import numba as nb
from concurrent.futures import ProcessPoolExecutor
from astropy.table import Table
import voids
from surveys import CAPS

SETS = {
    'ez': ('BGS', 'LRG1', 'LRG2', 'LRG+ELG'),
    'abacus': ('BGS', 'LRG1', 'LRG2', 'LRG+ELG'),
    'patchy': ('BOSS1', 'BOSS2'),
}
KINDS = ('large', 'small', 'vide')
DR, NR, NMU = 10.0, 20, 10
MANY = {'large': 30, 'small': 12, 'vide': 30}


@nb.njit(cache=True, parallel=True)
def _pairs(a, b, st, lo, cs, m0, m1, m2, dr, nr, nmu, nt):
    """b sorted into cubes. Angle to the direction of the middle of the pair"""
    H = np.zeros((nt, nr, nmu))
    R = dr * nr
    s = int(np.ceil(R / cs))
    for t in nb.prange(nt):
        for v in range(t, len(a), nt):
            a0 = int((a[v, 0] - lo[0]) / cs)
            b0 = int((a[v, 1] - lo[1]) / cs)
            c0 = int((a[v, 2] - lo[2]) / cs)
            for i in range(max(a0 - s, 0), min(a0 + s + 1, m0)):
                for j in range(max(b0 - s, 0), min(b0 + s + 1, m1)):
                    q0 = (i * m1 + j) * m2
                    u0 = max(c0 - s, 0)
                    u1 = min(c0 + s + 1, m2)
                    if u1 <= u0:
                        continue
                    for q in range(st[q0 + u0], st[q0 + u1]):
                        e0 = b[q, 0] - a[v, 0]
                        e1 = b[q, 1] - a[v, 1]
                        e2 = b[q, 2] - a[v, 2]
                        r = np.sqrt(e0 * e0 + e1 * e1 + e2 * e2)
                        if r < R and r > 1e-6:
                            g0 = b[q, 0] + a[v, 0]
                            g1 = b[q, 1] + a[v, 1]
                            g2 = b[q, 2] + a[v, 2]
                            H[
                                t,
                                int(r / dr),
                                min(
                                    int(
                                        abs(e0 * g0 + e1 * g1 + e2 * g2)
                                        / (r * np.sqrt(g0 * g0 + g1 * g1 + g2 * g2))
                                        * nmu
                                    ),
                                    nmu - 1,
                                ),
                            ] += 1
    return H


def pairs(a, b, cs=40.0):
    lo = np.minimum(a.min(0), b.min(0)) - 1.0
    m = np.ceil((np.maximum(a.max(0), b.max(0)) + 1 - lo) / cs).astype(int)
    st, o = voids._cells(b, lo, cs, *m)
    return _pairs(a, b[o], st, lo, cs, *m, DR, NR, NMU, voids.NT).sum(0)


def centres(job):
    out = []
    for cap in CAPS:
        f = '%s/%s_%s_%s.fits' % (*job[:2], cap, job[2])
        if not os.path.exists(f):
            return None
        t = Table.read(f)
        out.append(
            np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1)[
                np.asarray(t['clear'])
            ]
        )
    return out


def multipoles(DD, DR_, RR):
    """Landy and Szalay's estimator, its mean over the angle and its quadrupole. All counts divided by the number of possible pairs"""
    x = (DD - 2 * DR_ + RR) / RR
    mu = (np.arange(NMU) + 0.5) / NMU
    return np.stack([x.mean(1), (5 * (1.5 * mu**2 - 0.5) * x).mean(1)])


if __name__ == '__main__':
    folder = sys.argv[1]
    out = {}
    with ProcessPoolExecutor(min(48, os.cpu_count() // 2)) as ex:
        for w, slices in SETS.items():
            D = sorted(glob.glob(folder + '/mocks/%s/0*' % w))
            for n in slices:
                for k in KINDS:
                    M = [m for m in ex.map(centres, [(d, n, k) for d in D]) if m]
                    real = centres((folder + '/catalogs', n, k))
                    rng = np.random.default_rng(len(n))
                    X = []
                    for c in (0, 1):
                        who = np.concatenate([np.full(len(m[c]), i) for i, m in enumerate(M)])
                        pool = np.concatenate([m[c] for m in M])
                        nd = len(who) / len(M)
                        o = rng.permutation(len(who))
                        half = (
                            o[: int(min(len(o) // 2, MANY[k] * nd))],
                            o[len(o) // 2 :][: int(min(len(o) // 2, MANY[k] * nd))],
                        )
                        RR = pairs(pool[half[0]], pool[half[1]])
                        same = sum(
                            pairs(pool[half[0]][who[half[0]] == i], pool[half[1]][who[half[1]] == i])
                            for i in range(len(M))
                            if (who[half[0]] == i).any() and (who[half[1]] == i).any()
                        )
                        count = np.bincount(who[half[0]], minlength=len(M)).astype('f8') @ np.bincount(
                            who[half[1]], minlength=len(M)
                        )
                        RR = (RR - same) / (float(len(half[0])) * len(half[1]) - count)
                        for i, d in enumerate([real[c]] + [m[c] for m in M]):
                            q = o[who[o] != i - 1][: int(MANY[k] * nd)]
                            X.append(
                                (
                                    c,
                                    i,
                                    len(d),
                                    pairs(d, d) / (float(len(d)) * (len(d) - 1)),
                                    pairs(d, pool[q]) / (float(len(d)) * len(q)),
                                    RR,
                                )
                            )
                    N = len(M) + 1
                    both = []
                    for i in range(N):  # both caps together, weighted by their expected pairs
                        q = [x for x in X if x[1] == i]
                        f = [x[2] ** 2.0 for x in q]
                        both.append(multipoles(*(sum(a * x[j] for a, x in zip(f, q)) for j in (3, 4, 5))))
                    out['%s|%s|%s' % (w, n, k)] = np.array(both)
                    b = np.array(both)
                    r = (np.arange(NR) + 0.5) * DR
                    print(
                        '%-7s %-8s %-5s' % (w, n, k),
                        ' '.join(
                            '%d: %.3f (%.3f+-%.3f)'
                            % (r[j], b[0, 0, j], b[1:, 0, j].mean(), b[1:, 0, j].std(ddof=1))
                            for j in (2, 3, 4, 5, 7, 9, 12)
                        ),
                        flush=True,
                    )
    np.savez(folder + '/cluster.npz', **out)
