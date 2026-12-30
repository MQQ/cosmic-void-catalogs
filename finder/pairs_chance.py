"""Does the agreement between two surveys rise with the probability that a void is truly empty? (Added on 30 December 2026, after the final reading of the real surveys. Nothing in the catalogs or in the cosmology was changed.)

    python pairs_chance.py show /data <file>.npz        the voids of pairs.py, by their probability: found again by the other survey, and how many of its galaxies are there
    python pairs_chance.py places /data <work>          the same galaxies around random places

The voids of a pair of surveys come from samples smoothed alike and without shared galaxies, so they need their own probability. It is learned from the ten simulated pairs, whose matter is known: the model that judges one half of
them has learned from the other half, and the real pair is judged by a model learned from all ten. Errors of the real numbers are the scatter from one simulated pair to the next.
The file has for each pair the real counts, (2 sides, bins + 2, 4): voids, those found again, galaxies of the other survey within 20 Mpc/h (close: 10), and the number expected there. The same for the ten simulated pairs, (10, 2, bins + 2, 6),
with two more: those found again by chance, that is in the next simulated pair, and the truly empty ones. The last two bins are all voids, and those above 0.8.
"""

import os
import sys
import shutil
import numpy as np
from scipy.spatial import cKDTree
import truth
import pairs
import surveys
import catalog
from outline import Outline

EDGES = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001])
PAIRS = ('close', 'near', 'middle', 'far')


class Side:
    """one of the two samples as a table that truth.clues can read"""

    colnames = ()

    def __init__(s, q, n):
        s.q, s.n = q, str(n)
        s.meta = {'SPACING': float(q['density' + s.n]) ** (-1 / 3)}

    def __getitem__(s, c):
        return s.q[c + s.n]


read = lambda folder, which, pair: [
    dict(np.load(folder + '/pairs/%s/%s_%s.npz' % (which, pair, c))) for c in pairs.caps(pair)
]
near = lambda a, b: cKDTree(b).query(a)[0] if len(b) else np.full(len(a), 1e9)


def rows(f, n, pair, other=None):
    """clues, clear of the edges, distance to the next void of the other survey, its galaxies there and those expected, truly empty"""
    get = lambda k: np.concatenate([q[k + str(n)] for q in f])
    R = '10' if pair == 'close' else '20'
    return dict(
        clues=np.concatenate([truth.clues(Side(q, n)) for q in f]),
        ok=get('clear'),
        d=np.concatenate([near(q['x%d' % n], h['x%d' % (1 - n)]) for q, h in zip(f, other or f)]),
        w=get('other_w' + R),
        e=get('other_e' + R),
        empty=get('rank') < 0.1 if 'rank%d' % n in f[0] else None,
    )


def show(folder, out):
    A = {}
    bins = list(zip(EDGES[:-1], EDGES[1:])) + [(0, 2), (0.8, 2)]
    for pair in PAIRS:
        a, b, z0, z1 = pairs.PAIRS[pair]
        M = [read(folder, '%04d' % i, pair) for i in range(10)]
        R = read(folder, 'real', pair)
        r0 = pairs.NEAR.get(pair, 15.0)
        s0 = pairs.SIGMA.get(pair, 19.0)
        print(
            '=== %s: %s and %s, z %.2f to %.2f, smoothed over %g Mpc/h, found again within %g Mpc/h'
            % (pair, a, b, z0, z1, s0, r0)
        )
        real, mocks = np.zeros((2, len(bins), 4)), np.zeros((10, 2, len(bins), 6))
        for n in (0, 1):
            S = [rows(f, n, pair) for f in M]
            luck = [rows(f, n, pair, M[(i + 1) % 10])['d'] for i, f in enumerate(M)]
            fit = lambda ids: truth.Chance().fit(
                np.concatenate([S[i]['clues'] for i in ids]), np.concatenate([S[i]['empty'] for i in ids])
            )
            half = fit(range(5, 10)), fit(range(5))
            P = [half[i // 5](S[i]['clues']) for i in range(10)]
            r = rows(R, n, pair)
            p = fit(range(10))(r['clues'])
            print(
                '  voids of %s: %d real ones clear of the edges, mean probability %.3f; %d in a simulated pair, mean probability %.3f, truly empty %.3f'
                % (
                    (a, b)[n],
                    r['ok'].sum(),
                    p[r['ok']].mean(),
                    sum(s['ok'].sum() for s in S) // 10,
                    np.concatenate([q[s['ok']] for q, s in zip(P, S)]).mean(),
                    np.concatenate([s['empty'][s['ok']] for s in S]).mean(),
                )
            )
            for b_, (lo, hi) in enumerate(bins):
                q = r['ok'] & (p >= lo) & (p < hi)
                K = [s['ok'] & (c >= lo) & (c < hi) for s, c in zip(S, P)]
                join = lambda f: np.concatenate([f(i)[K[i]] for i in range(10)])
                d, w, e, y = (join(lambda i, k=k: S[i][k]) for k in ('d', 'w', 'e', 'empty'))
                c = join(lambda i: luck[i])
                one = np.array(
                    [
                        ((S[i]['d'][K[i]] < r0).mean(), S[i]['w'][K[i]].sum() / S[i]['e'][K[i]].sum())
                        for i in range(10)
                        if K[i].sum() > 2
                    ]
                )
                spread = one.std(0, ddof=1) if len(one) > 3 else (np.nan, np.nan)
                t = [
                    q.sum(),
                    (r['d'][q] < r0).mean() if q.any() else np.nan,
                    r['w'][q].sum() / max(r['e'][q].sum(), 1e-9),
                    (d < r0).mean(),
                    spread[0],
                    w.sum() / e.sum(),
                    spread[1],
                    (c < r0).mean(),
                    y.mean(),
                ]
                real[n, b_] = q.sum(), (r['d'][q] < r0).sum(), r['w'][q].sum(), r['e'][q].sum()
                mocks[:, n, b_] = [
                    (
                        K[i].sum(),
                        (S[i]['d'][K[i]] < r0).sum(),
                        S[i]['w'][K[i]].sum(),
                        S[i]['e'][K[i]].sum(),
                        (luck[i][K[i]] < r0).sum(),
                        S[i]['empty'][K[i]].sum(),
                    )
                    for i in range(10)
                ]
                print(
                    '    probability %.1f to %.1f: %5d real, found again %.3f, simulated %.3f +- %.3f, by chance %.3f | galaxies of the other survey %.3f, simulated %.3f +- %.3f | places with less than half the usual number %.3f, simulated %.3f | truly empty %.2f; of these found again %.3f, of the others %.3f'
                    % (
                        lo,
                        min(hi, 1),
                        *t[:2],
                        *t[3:5],
                        t[7],
                        t[2],
                        *t[5:7],
                        (r['w'][q] / r['e'][q] < 0.5).mean() if q.any() else np.nan,
                        (w / e < 0.5).mean(),
                        t[8],
                        (d[y] < r0).mean(),
                        (d[~y] < r0).mean(),
                    )
                )
            for tag, lo in (('all', 0.0), ('probability above 0.8', 0.8)):
                q = r['ok'] & (p >= lo)
                d, c = (
                    np.concatenate([f(i)[S[i]['ok'] & (P[i] >= lo)] for i in range(10)])
                    for f in (lambda i: S[i]['d'], lambda i: luck[i])
                )
                print(
                    '    %-22s a void of the other survey within x smoothing lengths (real, simulated, by chance): '
                    % tag
                    + ' | '.join(
                        '%.2f: %.2f %.2f %.2f'
                        % (x, (r['d'][q] < x * s0).mean(), (d < x * s0).mean(), (c < x * s0).mean())
                        for x in (0.25, 0.5, 0.79, 1, 1.5, 2)
                    )
                )
        A[pair + '_real'], A[pair + '_mocks'] = real, mocks
    np.savez(out, edges=EDGES, **A)


def places(folder, work):
    for pair in PAIRS:
        w = work + '/places_' + pair
        shutil.rmtree(w, ignore_errors=True)
        pairs.samples('real', pair, w, folder)
        a, b, z0, z1 = pairs.PAIRS[pair]
        s = pairs.SIGMA.get(pair, 19.0)
        R = '10' if pair == 'close' else '20'
        got = [], []
        for cap in pairs.caps(pair):
            P = []
            for k in (a, b):
                surveys.SLICES[pair + k] = ([k], z0, z1)
                P.append(surveys.load(pair + k, cap, w))
            O = Outline(
                P[0].outline.sky & P[1].outline.sky,
                max(p.outline.r0 for p in P),
                min(p.outline.r1 for p in P),
            )
            rng = np.random.default_rng(5)
            for p in P:
                for x, ww in (('g', 'wg'), ('r', 'wr')):
                    q = getattr(p, x)
                    d = np.sqrt((q**2).sum(1))
                    k = (d > O.r0) & (d < O.r1)
                    setattr(p, x, q[k])
                    setattr(p, ww, getattr(p, ww)[k])
                p.outline = O
            x = P[0].r[rng.choice(len(P[0].r), 60000, p=P[0].wr / P[0].wr.sum())] + rng.uniform(
                -3, 3, (60000, 3)
            )
            x = x[O.cover(x, 2 * s) >= 0.9]
            for n, p in enumerate(P):
                m = catalog.measure(p, x, s)
                got[n].append((m['w' + R], m['e' + R]))
        for n in (0, 1):
            q = np.concatenate(got[n], 1)
            print(
                '%s: %d random places, the galaxies of %s within %s Mpc/h: less than half the usual number at %.3f of them, on average %.3f'
                % (pair, q.shape[1], (a, b)[n], R, (q[0] / q[1] < 0.5).mean(), q[0].sum() / q[1].sum()),
                flush=True,
            )
        shutil.rmtree(w)


if __name__ == '__main__':
    {'show': show, 'places': places}[sys.argv[1]](*sys.argv[2:4])
