"""Why does the chance that DESI's own mocks teach miss in our own surveys, most in BGS? The lost fibres, or the places of the galaxies in their halos?

    WHOLE=/ram/whole python test_teachers.py /data        (the lists of DESI's mocks with and without lost fibres, and those of r00, must be there: job.py, truth.py own)

Three teachers and three tests: DESI's mocks as they are, the same as if no fibre were lost (four draws), and r00. The first five simulations teach, the other five test. Only the learning pile (docs/test-set.md).
"""

import os
import sys
import numpy as np
import truth
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from truth import CAPS, KINDS, OUTPUTS, Matter, chances, clues, lists, near, output, report, xyz, Chance

F = sys.argv[1]
N = ('BGS', 'LRG1', 'LRG2', 'LRG+ELG')


def phase(i):
    """the voids of DESI's mock i as if no fibre were lost (four draws): sample, finder, clues, truly empty, clear"""
    out = []
    L = [(j, *q) for j in range(i, i + 400, 100) for q in lists(F, j, ('whole',)) if q[0] in N and len(q[3])]
    R = [np.full(len(q[4]), np.nan) for q in L]
    for o, z in enumerate(OUTPUTS):
        S = [np.flatnonzero(np.broadcast_to(output(q[1], q[4]['z']), len(q[4])) == o) for q in L]
        if not any(len(s) for s in S):
            continue
        M = Matter(F, i, z)
        for q, s, r in zip(L, S, R):
            if len(s):
                r[s] = M(xyz(q[4])[s])['rank%d' % near(q[1])]
        del M
    return [(q[1], q[3], i, clues(q[4]), r < 0.1, np.asarray(q[4]['clear'])) for q, r in zip(L, R)]


def known(w, ids):
    out = []
    for i, j in ids:
        f = F + '/mocks/%s/%04d/truth.npz' % (w, j)
        if not os.path.exists(f):
            continue
        T = np.load(f)
        for n, c, k, t in lists(F, j, (w,)):
            key = '%s_%s_%s_rank%d' % (n, c, k, near(n))
            if n in N and key in T.files:
                out.append((n, k, i, clues(t), T[key] < 0.1, np.asarray(t['clear'])))
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(4, mp_context=get_context('spawn')) as ex:
        W = sum(ex.map(phase, range(10)), [])
    A = known('abacus', [(i, i) for i in range(10)])
    O = known('r00', [(i, 10 * i + v) for i in range(10) for v in range(4)])
    C = chances(F)
    D = {'DESI': A, 'no fibre lost': W, 'ours (r00)': O}
    for k in ('large', 'small'):
        for n in N:
            print('=====', n, k)
            G = {}
            for w, L in D.items():
                q = [x for x in L if x[0] == n and x[1] == k]
                G[w] = tuple(
                    np.concatenate([(np.full(len(x[4]), x[2]) if a == 2 else x[a])[x[5]] for x in q])
                    for a in (2, 3, 4)
                )
            for w, (i, X, y) in G.items():
                report('taught by DESI, in %s' % w, C[k][n](X), y)
            for (
                a
            ) in G:  # taught by the first five simulations of one set, tested in the other five of each set
                i, X, y = G[a]
                m = Chance().fit(X[i < 5], y[i < 5])
                for b, (j, U, v) in G.items():
                    p = m(U[j >= 5])
                    u = v[j >= 5]
                    print(
                        '    taught by %-14s tested in %-14s %6d voids, truly empty %.3f, expected %.3f, Brier %.4f'
                        % (a, b, len(u), u.mean(), p.mean(), ((p - u) ** 2).mean()),
                        flush=True,
                    )
