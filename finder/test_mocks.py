"""Are the official mocks read correctly, and is the expected density good enough?

test_mocks.py density real 0 LRG2 SGC <work> /data   the voids of the real survey with the expected density from four files of random points, from two of them, and with the random points
test_mocks.py density ez 2 LRG2 SGC <work> /data     the voids of a mock with its own map of the sky, and with that of mock 1
test_mocks.py phases 0-3 /data                       which simulation belongs to which AbacusSummit mock: the mean matter contrast at the places of the galaxies
"""

import sys
import os
import shutil
import warnings
import numpy as np

warnings.simplefilter('ignore')
import surveys
import catalog
import mocks
from surveys import CAPS
from scipy.spatial import cKDTree

job, folder = sys.argv[1], sys.argv[-1]


def points(folder, kind, cap, p, n=25):
    """the official random points instead of the lattice, at most n per galaxy"""
    import fitsio

    f, m = surveys.FILES[kind]
    r = np.concatenate(
        [
            np.stack(
                surveys.inreach(
                    fitsio.read(
                        folder + '/raw/desi/%s_%s_ran%d.fits' % (f, cap, i),
                        columns=['RA', 'DEC', 'Z', 'WEIGHT'],
                    ),
                    kind,
                )
            )
            for i in range(4)
        ],
        1,
    )
    d = surveys.dist(r[2])
    r = r[:, (d > p.outline.r0) & (d < p.outline.r1)]
    r = r[:, np.random.default_rng(1).permutation(r.shape[1])[: n * len(p.g)]]
    p.r = surveys.xyz(r[0], r[1], surveys.dist(r[2]))
    p.wr = r[3] * p.wg.sum() / r[3].sum()
    return p


if job == 'density':
    which, i, name, cap, work = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
    kind = surveys.SLICES[name][0][0]
    sets, found = {}, {}
    if which == 'real':
        for tag, a, b in (('four files', 0, 4), ('files 0, 1', 0, 2), ('files 2, 3', 2, 4)):
            surveys.save(work + '/t', kind, *surveys.desi(folder, kind, a, b))
            sets[tag] = surveys.load(name, cap, work + '/t')
        sets['25 random points per galaxy'] = points(folder, kind, cap, surveys.load(name, cap, work + '/t'))
        pairs = [
            ('four files', 'files 0, 1'),
            ('files 0, 1', 'files 2, 3'),
            ('four files', '25 random points per galaxy'),
        ]
    else:
        dat = mocks.galaxies(which, i, work, kind)
        g = [surveys.inreach(q, kind) for q in dat]
        for tag, m in (
            ('own sky', mocks.skies(which, i, work, kind, dat)),
            (
                'sky of mock 1',
                list(np.load(folder + '/mocks/skies/%s_%s.npz' % (which, kind))['place'].astype('f8')),
            ),
        ):
            surveys.save(work + '/t', kind, g, m, surveys.halves())
            sets[tag] = surveys.load(name, cap, work + '/t')
        pairs = [('own sky', 'sky of mock 1')]
    for k, p in sets.items():
        for size, q in (('large', 1.0), ('small', 0.6)):
            s = p.spacing
            t = catalog.table(p, catalog.ours(p, q * s, s), s)
            found[k, size] = (
                np.stack([np.asarray(t[a]) for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1),
                np.asarray(t['clear']),
            )
            print(
                '%-28s %s: %d voids, %d clear, area %.0f deg2, spacing %.2f, %d points'
                % (k, size, len(t), t['clear'].sum(), p.area, s, len(p.r)),
                flush=True,
            )
    for a, b in pairs:
        for size in ('large', 'small'):
            (x, ok), (y, _) = found[a, size], found[b, size]
            q = cKDTree(y).query(x)[0]
            print(
                '%s -> %s, %s: again within 1 Mpc/h: all %.3f, clear %.3f, the 300 largest %.3f; within 0.3 spacings: %.3f, %.3f, %.3f'
                % (
                    (a, b, size)
                    + tuple((q[k] < R).mean() for R in (1.0, 0.3 * s) for k in (slice(None), ok, slice(300)))
                ),
                flush=True,
            )
    shutil.rmtree(work + '/t')

if job == 'phases':
    import voids

    a, b = map(int, sys.argv[2].split('-'))
    D = {}
    for ph in range(a, b + 1):
        D[ph] = voids.gauss(
            np.load(folder + '/matter/ph%03d_z0.800.npz' % ph)['delta'], 10.0, 5.0
        )  # smoothed over 10 Mpc/h
    for i in range(a, b + 1):
        for kind, z0, z1 in (('LRG', 0.68, 0.9), ('ELG', 0.8, 1.1), ('BGS', 0.15, 0.4)):
            g = np.concatenate(
                [np.load(folder + '/mocks/galaxies/abacus_%04d_%s_%s.npy' % (i, kind, c)) for c in CAPS], 1
            )
            g = g[:, (g[2] > z0) & (g[2] < z1)]
            x = surveys.xyz(g[0], g[1], surveys.dist(g[2]))
            k = (((x + 1000) % 2000) / 5).astype(int) % 400
            print(
                'mock %d %s: matter contrast at its galaxies ' % (i, kind),
                '  '.join(
                    'phase %d: %+.3f' % (ph, q[k[:, 0], k[:, 1], k[:, 2]].mean()) for ph, q in D.items()
                ),
                flush=True,
            )
