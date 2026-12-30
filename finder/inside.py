"""Why do the real voids hold more galaxies near their centres than the simulated ones? What the recipes for the galaxies change there, all at the same density and the same clustering.

    python inside.py recipes /data              every recipe over r00, in the same surveys (phases 0-5, observers 0 and 1). Simulations only
    python inside.py real /data                 the real surveys over r00, and with which recipe they agree. After the freeze

Counted are the galaxies near the centres of all voids that are clear of the edges, over the galaxies expected there: within 20 Mpc/h, for the two dense samples within 10. In the usual maps. What DESI's lost fibres change
comes from DESI's own mocks 0 to 9 with and without them, and is taken off the real numbers."""

import glob
import os
import sys
import numpy as np
from astropy.io import fits
from concurrent.futures import ProcessPoolExecutor as Pool

SAMPLES = ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'LRG1', 'BOSS2', 'LRG2', 'LRG+ELG')
RECIPES = ['r%02d' % i for i in range(15)]
SAME = [10 * p + v for p in range(6) for v in (0, 1)]
ALL = [10 * p + v for p in range(10) for v in range(4)]
DESI = ('BGS20', 'BGS', 'LRG1', 'LRG2', 'LRG+ELG')


def count(folder):
    """for each sample, large and small voids: galaxies near the centres, those expected, and the number of voids"""
    o = np.zeros((len(SAMPLES), 2, 3))
    for s, n in enumerate(SAMPLES):
        r = '10' if n in ('SDSS', 'BGS20') else '20'
        for k, kind in enumerate(('large', 'small')):
            for f in glob.glob(folder + '/%s_[NS]GC_%s.fits' % (n, kind)):
                t = fits.getdata(f, 1)
                q = np.asarray(t['clear'], bool)
                o[s, k] += (t['w' + r][q].sum(), t['e' + r][q].sum(), q.sum())
    return o


def many(D):
    with Pool(int(os.environ.get('NT', 4))) as p:
        return np.array(list(p.map(count, D)))


line = lambda v, s='%+8.1f': ' '.join(s % x for x in v)

if __name__ == '__main__':
    job, folder = sys.argv[1], sys.argv[-1]
    X = (
        many(['%s/mocks/%s/%04d' % (folder, r, i) for r in RECIPES for i in SAME])
        .reshape(len(RECIPES), 6, 2, len(SAMPLES), 2, 3)
        .sum(2)
    )
    share = lambda x: x[..., 0] / x[..., 1]
    A, W = many(['%s/mocks/abacus/%04d' % (folder, i) for i in range(10)]), many(
        ['%s/mocks/whole/%04d' % (folder, i + 100 * d) for i in range(10) for d in range(4)]
    ).reshape(10, 4, len(SAMPLES), 2, 3).sum(1)
    on = np.array([n in DESI for n in SAMPLES])[:, None]
    with np.errstate(invalid='ignore'):
        F = np.where(on, 100 * (share(A.sum(0)) / share(W.sum(0)) - 1), 0)
        Fe = np.where(on, 100 * (share(A) / share(W)).std(0, ddof=1) / 10**0.5, 0)
    if job == 'real':
        T = count(folder + '/catalogs')
        Y = many(['%s/mocks/r00/%04d' % (folder, i) for i in ALL])
        own = share(Y.sum(0))
        each = np.array([share(Y[j : j + 1].sum(0)) for j in range(len(Y))])
    for k, kind in enumerate(('large', 'small')):
        a = share(X.sum(1))[..., k]
        e = share(X)[..., k]
        m = 100 * (a[1:] / a[0] - 1)
        print(
            '%s voids: galaxies near the centres in percent, against r00%s%s'
            % (kind, ' ' * 10, ' '.join('%8s' % n for n in SAMPLES))
        )
        print('%-60s' % '  share of the expected number, r00' + line(a[0], '%8.3f'))
        for j, r in enumerate(RECIPES[1:], 1):
            print(
                '%-60s' % ('  ' + r)
                + line(m[j - 1])
                + '   | error '
                + line(100 * (e[j] / e[0]).std(0, ddof=1) / 6**0.5, '%.1f')
            )
        print('%-60s' % '  what lost fibres change' + line(F[:, k]) + '   | error ' + line(Fe[:, k], '%.1f'))
        if job != 'real':
            continue
        d, s = 100 * (share(T)[:, k] / own[:, k] - 1) - F[:, k], np.hypot(
            100 * each[..., k].std(0, ddof=1) / own[:, k], Fe[:, k]
        )
        print(
            '%-60s' % '  the real surveys, without the effect of lost fibres'
            + line(d)
            + '   | error '
            + line(s, '%.1f')
        )
        rest = [((d - v) / s) for v in np.vstack([0 * d, m])]
        print(
            '  what is left with each recipe, chi2 for %d samples: ' % len(d)
            + ', '.join('%s %.0f' % (r, (v**2).sum()) for r, v in zip(RECIPES, rest))
        )
