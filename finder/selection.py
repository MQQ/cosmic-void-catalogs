"""Are the galaxies of our own mocks (set r00 of recipes.py) selected like the real ones? Three questions, asked on 30 December 2026, after the real surveys had been read. The answers changed nothing in the catalogs or the cosmology.
numbers      how many galaxies at each redshift, real and ours, how dense the real sample is there (a sample cut by luminosity is complete if that stays the same), and how unequal the weights of the real ones are
clustering   how much the maps vary, smoothed over 10 and 19 Mpc/h, in the near, middle and far third of each sample's redshifts (from the files of fields.py)
fibers       how many galaxies SDSS and BOSS lost because two fibers can't be close: SDSS gives such a galaxy the redshift of its neighbor, BOSS gives its weight to the neighbor
twice        (31 December) SDSS's sample holds these galaxies already, but our weight, one over the completeness of the sector, makes up for them again. By how much is the density wrong from sector to sector?

python selection.py /data <surveys>          <surveys> holds r00/0000_SDSS.npz and so on, from recipes.py"""

import glob
import sys
import numpy as np
from scipy.spatial import cKDTree

CAPS = ('NGC', 'SGC')
SL = {
    'SDSS': (0.02, 0.106),
    'BGS20': (0.02, 0.24),
    'BGS': (0.1, 0.4),
    'BOSS1': (0.2, 0.5),
    'BOSS2': (0.5, 0.75),
    'LRG1': (0.4, 0.6),
    'LRG2': (0.6, 0.8),
    'LRG+ELG': (0.8, 1.1),
}


def chi(z):
    q = np.linspace(0, 1.3, 26001)
    s = 1 / np.sqrt(0.3152 * (1 + q) ** 3 + 0.6848)
    return np.interp(z, q, np.r_[0, np.cumsum((s[1:] + s[:-1]) / 2 * np.diff(q))])


def numbers(folder, ours):
    from surveys import REACH

    for k in ('SDSS', 'BGS20', 'BGS', 'BOSS', 'LRG', 'ELG'):
        a, b = REACH[k]
        e = np.linspace(a, b, 23 if k == 'BOSS' else 16)
        g = np.concatenate([np.load('%s/small/%s_%s.npz' % (folder, k, c))['g'] for c in CAPS], 1)
        n, w, v = (np.histogram(g[2], e, weights=g[3].astype('f8') ** p)[0] for p in (0, 1, 2))
        M = np.array(
            [
                np.histogram(np.load(f)['x'][2], e)[0]
                for f in sorted(glob.glob('%s/r00/00*_%s.npz' % (ours, k)))
            ]
        )
        m = M.mean(0)
        line = lambda s, x, t: print('  %-34s' % s, ' '.join(t % y for y in x))
        d = w / np.diff(chi(e) ** 3)
        print(
            '%s: %d real galaxies, ours over real %.4f (%d mocks)' % (k, n.sum(), m.sum() / n.sum(), len(M))
        )
        line('redshift', (e[1:] + e[:-1]) / 2, '%6.3f')
        line('real', n, '%6d')
        line('density, weighted, over its mean', d / (w.sum() / np.diff(chi(e[[0, -1]]) ** 3)), '%6.3f')
        line('ours over real', m / n, '%6.3f')
        line('noise of the weights, <w2>/<w>2', v * n / w**2, '%6.3f')


def clustering(folder):
    real = dict(np.load(folder + '/fields/real/0000.npz'))
    M = [dict(np.load(f)) for f in sorted(glob.glob(folder + '/fields/r00/0*.npz'))]
    both = lambda q, k: sum(q[k % c] for c in CAPS if k % c in q)

    def var(q, n, s):
        g = lambda k: both(q, n + '_%s_' + '%d_' % s + k)
        c = g('cells')
        return np.r_[
            g('square').sum() / c.sum() - (g('mean').sum() / c.sum()) ** 2 - g('noise').sum() / c.sum(),
            g('square') / c - (g('mean') / c) ** 2 - g('noise') / c,
        ]

    out = 0
    many = 0
    for s in (10, 19):
        print(
            'Smoothed over %d Mpc/h: variance of the density without the noise of the galaxies, real over ours (%d mocks; the error is the scatter of one mock)'
            % (s, len(M))
        )
        for n in SL:
            b = np.array([var(q, n, s) for q in M if n + '_NGC_%d_cells' % s in q])
            if len(b) < 3:
                print('  %-8s no maps with this smoothing' % n)
                continue
            r, e = var(real, n, s) / b.mean(0), b.std(0, ddof=1) / b.mean(0)
            print(
                '  %-8s all %.3f +- %.3f | near, middle, far ' % (n, r[0], e[0])
                + '  '.join('%.3f +- %.3f' % x for x in zip(r[1:], e[1:]))
            )
            if s == 10:
                many += 3
                bad = (np.round(np.abs(r[1:] - 1), 2) > 0.08) & (np.abs(r[1:] - 1) > e[1:])
                out += bad.sum()
    print(
        'Smoothed over 10 Mpc/h, %d of %d thirds agree within 8%% or within the scatter of one mock'
        % (many - out, many)
    )


def fibers(folder, ours):
    import fitsio
    import astropy.io.fits as pf

    u = lambda a, d: np.stack(
        [
            np.cos(np.radians(d)) * np.cos(np.radians(a)),
            np.cos(np.radians(d)) * np.sin(np.radians(a)),
            np.sin(np.radians(d)),
        ],
        1,
    )
    near = lambda a, d, sep: cKDTree(u(np.asarray(a, 'f8'), np.asarray(d, 'f8'))).query_pairs(
        2 * np.sin(np.radians(sep / 3600) / 2), output_type='ndarray'
    )
    d = fitsio.read(folder + '/raw/sdss/bright0.fits')
    f = fitsio.read(folder + '/raw/sdss/lss_geometry.fits')['FGOTMAIN'][d['ILSS']]
    d = d[(d['Z'] > 0.02) & (d['Z'] < 0.106) & (d['ABSM'][:, 2] < -20) & (f > 0.5)]
    p = near(d['RA'], d['DEC'], 55)
    same = d['Z'][p[:, 0]] == d['Z'][p[:, 1]]
    fixed = (
        d['LETTER_MASK'] & 32
    ) > 0  # bit 5 of the catalog's own mask: the redshift comes from fixing a collision
    print(
        'SDSS: %d galaxies, %.4f of them have the redshift of their neighbor, by the mark in the catalog (LETTER_FIXED); %d pairs closer than 55 arcsec, %.3f of them with exactly the same redshift'
        % (len(d), fixed.mean(), len(p), same.mean())
    )
    print(
        '  is it complete? 99%% of the galaxies beyond z = .1 are brighter than r = %.2f (the limit of the sample is 17.6); fainter than M = -20.25: '
        % np.percentile(d['M'][d['Z'] > 0.1], 99)
        + ', '.join(
            '%.3f at z %.3f to %.3f' % ((d['ABSM'][:, 2][(d['Z'] > a) & (d['Z'] < b)] > -20.25).mean(), a, b)
            for a, b in ((0.02, 0.06), (0.06, 0.08), (0.08, 0.09), (0.09, 0.1), (0.1, 0.106))
        )
    )
    for c, name in (('NGC', 'North'), ('SGC', 'South')):
        with pf.open('%s/raw/boss/%s.fits.gz' % (folder, name), memmap=False) as h:
            b = h[1].data
            k = (b['Z'] > 0.2) & (b['Z'] < 0.75)
            z, cp, nz = (np.asarray(b[x][k], 'f8') for x in ('Z', 'WEIGHT_CP', 'WEIGHT_NOZ'))
        print(
            'BOSS, %s: %d galaxies; for each of them %.4f lost to a neighbor\'s fiber and %.4f failed redshifts; lost, by redshift: '
            % (c, len(z), (cp - 1).mean(), (nz - 1).mean())
            + ', '.join(
                '%.2f %.4f' % (x, (cp[(z >= x) & (z < x + 0.05)] - 1).mean())
                for x in np.arange(0.2, 0.75, 0.05)
            )
        )
    for k, sep in (('SDSS', 55), ('BOSS', 62)):
        x = np.load('%s/r00/0000_%s.npz' % (ours, k))['x']
        p = near(x[0], x[1], sep)
        print(
            'Ours, %s: %.4f pairs closer than %d arcsec per galaxy, %.3f of them at the same place (redshifts within .003)'
            % (k, len(p) / x.shape[1], sep, (np.abs(x[2][p[:, 0]] - x[2][p[:, 1]]) < 0.003).mean())
        )


def twice(folder):
    import fitsio

    R = folder + '/raw/sdss/'
    f = fitsio.read(R + 'lss_geometry.fits', columns=['FGOTMAIN'])['FGOTMAIN'].astype('f8')
    g = fitsio.read(R + 'bright0.fits', columns=['ILSS', 'LETTER_MASK'])
    fixed = (g['LETTER_MASK'] & 32) > 0
    fg = f[g['ILSS']]
    fr = f[np.concatenate([fitsio.read(R + 'ran%d.fits' % i, columns=['ILSS']) for i in range(10)])['ILSS']]
    k, n = fg > 0.5, (fr > 0.5).sum()
    print(
        'SDSS, galaxies per random point over the mean, by the completeness of the sector: with spectra of their own | all in the sample | all, with our weight'
    )
    for a, b in (
        (0.5, 0.8),
        (0.8, 0.88),
        (0.88, 0.91),
        (0.91, 0.93),
        (0.93, 0.95),
        (0.95, 0.97),
        (0.97, 0.99),
        (0.99, 1.01),
    ):
        r = ((fr >= a) & (fr < b)).sum()
        q = (fg >= a) & (fg < b)
        if r:
            print(
                '  completeness %.2f to %.2f, %.3f of the area: %.3f | %.3f | %.3f'
                % (
                    a,
                    min(b, 1),
                    r / n,
                    (q & ~fixed).sum() / r / ((k & ~fixed).sum() / n),
                    q.sum() / r / (k.sum() / n),
                    (1 / fg[q]).sum() / r / ((1 / fg[k]).sum() / n),
                )
            )


if __name__ == '__main__':
    numbers(*sys.argv[1:3])
    clustering(sys.argv[1])
    fibers(*sys.argv[1:3])
    twice(sys.argv[1])
