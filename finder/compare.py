"""Do the official mocks look like the data? Numbers, sizes, emptiness and profiles of the voids, real surveys against mocks.

    python compare.py /data [set]        one line per slice, finder and statistic; everything it computed goes to /data/compare.npz

Only voids clear of the edges, both caps together. The probability is that of a larger difference by chance, from the scatter between the mocks and their number (Hotelling's test).
"""

import sys
import os
import glob
import numpy as np
from astropy.table import Table
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import f as F

SLICES = {
    'SDSS': ('abacus',),
    'BGS20': ('abacus',),
    'BGS': ('ez', 'abacus'),
    'BOSS1': ('patchy',),
    'BOSS2': ('patchy',),
    'LRG1': ('ez', 'abacus'),
    'LRG2': ('ez', 'abacus'),
    'LRG+ELG': ('ez', 'abacus'),
}
KINDS = ('large', 'small', 'vide')
SIZE = np.array([0, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 99.0])
CAPS = ('NGC', 'SGC')
MU = (np.arange(20) + 0.5) / 20
L2 = 1.5 * MU**2 - 0.5


def one(job):
    """the numbers of one survey or mock"""
    folder, name, kind = job
    T = [folder + '/%s_%s_%s' % (name, c, kind) for c in CAPS]
    if not all(os.path.exists(f + '.npz') for f in T):
        return None
    t = [Table.read(f + '.fits') for f in T]
    get = lambda c: np.concatenate([np.asarray(q[c], 'f8')[np.asarray(q['clear'])] for q in t])
    s = t[0].meta['SPACING']
    size = get('r_half') / s
    st = [np.load(f + '.npz') for f in T]
    D, R = (sum(q[k].astype('f8') for q in st).sum(0) for k in 'DR')
    two = lambda a: a[:30].reshape(15, 2, -1).sum(1)
    D, R = two(D), two(R)  # shells of 6 Mpc/h out to 90
    x = D / np.maximum(R, 1e-9)
    return dict(
        number=[len(size)],
        sizes=np.histogram(size, SIZE)[0],
        median=[np.nanmedian(size) * s],
        none=[(get('n20') == 0).mean()],
        inside=[get('w20').sum() / get('e20').sum()],
        profile=D.sum(1) / R.sum(1),
        squash=(5 * L2 * (x - 1)).mean(1),
        spacing=[s],
        galaxies=[sum(q.meta['NGAL'] for q in t)],
    )


def chance(d, m):
    """probability of a larger difference between the data and the mean of the mocks"""
    n, p = m.shape
    if n < p + 5:
        return np.nan
    e = d - m.mean(0)
    T2 = e @ np.linalg.solve(np.atleast_2d(np.cov(m.T)), e) / (1 + 1 / n)
    return F.sf(T2 * (n - p) / (p * (n - 1)), p, n - p)


if __name__ == '__main__':
    folder = sys.argv[1]
    keep = {}
    with ProcessPoolExecutor(min(32, os.cpu_count() // 2)) as ex:
        for name, sets in SLICES.items():
            for kind in KINDS:
                d = one((folder + '/catalogs', name, kind))
                if d is None:
                    continue
                for w in sys.argv[2:] or sets:
                    if w not in sets:
                        continue
                    m = [
                        q
                        for q in ex.map(
                            one, [(f, name, kind) for f in sorted(glob.glob(folder + '/mocks/%s/*' % w))]
                        )
                        if q
                    ]
                    if len(m) < 3:
                        continue
                    M = {k: np.array([q[k] for q in m], 'f8') for k in d}
                    keep.update({'%s|%s|%s|%s' % (name, kind, w, k): v for k, v in M.items()})
                    keep.update(
                        {'%s|%s|real|%s' % (name, kind, k): np.asarray(v, 'f8') for k, v in d.items()}
                    )
                    sig = lambda k: (d[k][0] - M[k].mean()) / M[k].std(ddof=1)
                    a = slice(1, 15)
                    print(
                        '%-8s %-5s %-6s %3d mocks | voids %6d, mocks %8.1f +- %5.1f (%+.1f sigma) | per galaxy %.3f | median size %.2f, %.2f (%+.1f) | no galaxy within 20: %.3f, %.3f (%+.1f) | density there %.3f, %.3f (%+.1f) | chance: sizes %.3f, profile %.3f, squash %.3f'
                        % (
                            name,
                            kind,
                            w,
                            len(m),
                            d['number'][0],
                            M['number'].mean(),
                            M['number'].std(ddof=1),
                            sig('number'),
                            d['number'][0] / d['galaxies'][0] / (M['number'] / M['galaxies']).mean(),
                            d['median'][0],
                            M['median'].mean(),
                            sig('median'),
                            d['none'][0],
                            M['none'].mean(),
                            sig('none'),
                            d['inside'][0],
                            M['inside'].mean(),
                            sig('inside'),
                            chance(np.asarray(d['sizes'], 'f8'), M['sizes']),
                            chance(d['profile'][a], M['profile'][:, a]),
                            chance(d['squash'][a], M['squash'][:, a]),
                        ),
                        flush=True,
                    )
    np.savez(folder + '/compare.npz', **keep)
