"""Every single void of the test behind Figure 2 of the paper: the chance that it got, and how much matter there really is around it. The same voids as in truth.py learn and calibration.py, those clear of the edges:
the first simulations teach, the others test.

    RULER=r00 python chance_voids.py /data <out>.npz        one minute with 16 cores. Its counts and shares are those that truth.py learn has printed

For each finder, one entry per void: its sample (the place in NAMES), its simulation, its chance, the share of all places of the simulation that have less matter within 20 Mpc/h (10 for SDSS and BGS20), and the matter contrast there.
Truly empty is a share below 0.1."""

import os
import sys
import numpy as np
import truth

NAMES = truth.SLICES + truth.THIN


def lists(folder, ids):
    """the lists of truth.taught, with the share and with the contrast"""
    mine, names, phases = truth.ours()
    there = lambda j: os.path.exists(folder + '/mocks/%s/%04d/truth.npz' % (mine, j))
    for w, i, j in [(w, i, i) for i in ids for w in ('abacus', 'thin')] + [
        (mine, i, 10 * i + v) for i in range(phases) for v in range(4) if there(10 * i + v)
    ]:
        T = np.load(folder + '/mocks/%s/%04d/truth.npz' % (w.replace('thin', 'abacus'), j))
        for n, c, k, t in truth.lists(folder, j, (w,)):
            q = '%s_%s_%s_' % (n, c, k)
            if (w == mine) == (n in names) and q + 'rank20' in T.files:
                yield i, n, k, t, T[q + 'rank%d' % truth.near(n)], T[q + 'delta%d' % truth.near(n)]


def main(folder, out, first=(0, 5), then=(6, 9)):
    Q = {k: [] for k in truth.KINDS}
    res = {}
    for i, n, k, t, r, d in lists(folder, range(first[0], then[1] + 1)):
        Q[k].append(
            (
                np.full(len(t), NAMES.index(n)),
                np.full(len(t), i),
                truth.clues(t),
                r,
                d,
                np.asarray(t['clear']),
            )
        )
    for k in truth.KINDS:
        n, i, X, r, d, ok = (np.concatenate(x) for x in zip(*Q[k]))
        use, test = truth.halves(np.array(NAMES)[n], i, first, then)
        p = np.full(len(n), np.nan)
        for s in range(len(NAMES)):
            a = n == s
            j = a & test & ok
            p[j] = truth.Chance().fit(X[a & use], r[a & use] < 0.1)(X[j])
            truth.report('%s, %s, clear' % (k, NAMES[s]), p[j], r[j] < 0.1)
        j = test & ok
        res.update(
            {
                '%s|%s' % (k, a): v[j].astype(b)
                for a, v, b in (
                    ('sample', n, 'i1'),
                    ('simulation', i, 'i1'),
                    ('chance', p, 'f4'),
                    ('rank', r, 'f4'),
                    ('contrast', d, 'f4'),
                )
            }
        )
    np.savez_compressed(out, names=NAMES, **res)


if __name__ == '__main__':
    main(*sys.argv[1:3])
