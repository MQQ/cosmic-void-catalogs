"""The 2017 catalog of 1,228 BOSS voids (arXiv:1602.02771) against ours. Are its voids in our lists, and how many of them are truly empty?

    python catalog_2017.py /data        reads the four files in /data/raw/catalog-2017, writes /data/catalogs/BOSS_2017.fits

Its voids came from ZOBOV, with a density threshold of 0.5 and at least 2 sigma of significance. Their centres are weighted by volume, as VIDE's are, and its map had a matter density of 0.3. Sky
positions and redshifts are turned into ours. The chance of being truly empty is learned from those of VIDE's voids in the mocks (DESI's bright and red samples, and our own surveys of BOSS) that pass the same cut in significance, from the galaxy counts around
the centre and the contrast between the void and its rim. Both catalogs take that contrast from ZOBOV. The other columns are not defined in the same way.
"""

import os
import sys
import glob
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
import surveys
import catalog
import truth

NAMES = (
    'id_2017',
    'ra',
    'dec',
    'z',
    'galaxies',
    'volume',
    'r_eff',
    'n_core',
    'core_contrast',
    'void_contrast',
    'p_noise',
    'edge_distance',
)
KINDS = ('large', 'small', 'vide')
TEACH = ('BGS', 'LRG1', 'LRG2') + truth.THIN
CUT = 1.57  # the contrast that noise reaches in 4.55% of its voids: the 2 sigma of 2017


def clues(t, contrast):
    return np.c_[truth.clues(t)[:, :9], np.log(np.maximum(np.asarray(contrast, 'f8'), 1e-3))]


def read(folder):
    T = []
    for f in sorted(glob.glob(folder + '/voids_BOSS_*.dat')):
        a = np.loadtxt(f)
        t = Table({k: a[:, i] for i, k in enumerate(NAMES)})
        t['sample'] = np.full(len(a), 'CMASS' if 'cmass' in f else 'LOWZ')
        t['cap'] = np.full(len(a), 'NGC' if 'ngc' in f else 'SGC')
        T.append(t)
    from astropy.table import vstack

    return vstack(T)


def model(folder, use, test):
    """the chance, learned on the voids of some mocks that pass the cut of 2017, tested on others, then learned from all"""
    Q = []
    for i, n, c, k, t, r in truth.taught(folder, range(min(use[0], test[0]), max(use[1], test[1]) + 1)):
        if k == 'vide' and n in TEACH:
            q = np.asarray(t['vide_contrast']) > CUT
            Q.append(
                (
                    np.full(q.sum(), n),
                    np.full(q.sum(), i),
                    clues(t, t['vide_contrast'])[q],
                    r[q] < 0.1,
                    np.asarray(t['clear'])[q],
                )
            )
    n, i, X, y, ok = (np.concatenate(q) for q in zip(*Q))
    a, b = truth.halves(n, i, use, test)
    m = truth.Chance().fit(X[a], y[a])
    for tag, q in (('clear', ok), ('clear, BOSS', ok & np.isin(n, truth.THIN)), ('near an edge', ~ok)):
        truth.report(tag, m(X[b & q]), y[b & q])
    return truth.Chance().fit(X, y)


def main(folder):
    t = read(folder + '/raw/catalog-2017')
    x = surveys.xyz(t['ra'], t['dec'], surveys.dist(np.asarray(t['z'])))
    M = model(folder, (0, 5), (6, 9))
    n = len(t)
    print(
        '%d voids, z %.3f to %.3f, radius %.0f to %.0f, median %.0f Mpc/h'
        % (n, t['z'].min(), t['z'].max(), t['r_eff'].min(), t['r_eff'].max(), np.median(t['r_eff']))
    )
    new = {
        k: np.full(n, np.nan, 'f4')
        for k in ['n20', 'w20', 'e20', 'r_half', 'cover', 'p_empty']
        + ['near_' + k for k in KINDS]
        + ['p_near_' + k for k in KINDS]
        + ['r_vide_near']
    }
    new['clear'] = np.zeros(n, bool)
    shifted = {k: [] for k in KINDS}
    where = np.full(n, '     ')
    for name in ('BOSS1', 'BOSS2'):
        s = catalog.spacing(name, folder)
        z0, z1 = surveys.SLICES[name][1:]
        for cap in surveys.CAPS:
            i = np.flatnonzero((t['z'] >= z0) & (t['z'] < z1) & (t['cap'] == cap))
            p = surveys.load(name, cap, folder)
            m = catalog.measure(p, x[i], s)
            q = Table(dict(m))
            q.meta['SPACING'] = s
            q['r_vide'] = 1.0
            q['vide_central'] = 1.0
            q['vide_contrast'] = 1.0
            q['vide_edge'] = 0
            where[i] = name
            for k in ('n20', 'w20', 'e20', 'r_half', 'cover', 'clear'):
                new[k][i] = m[k]
            new['p_empty'][i] = M(clues(q, t['void_contrast'][i]))
            for k in KINDS:
                T = [Table.read(folder + '/catalogs/%s_%s_%s.fits' % (b, cap, k)) for b in ('BOSS1', 'BOSS2')]
                c = np.concatenate([truth.xyz(q) for q in T])
                pe = np.concatenate([np.asarray(q['p_empty']) for q in T])
                d, j = cKDTree(c).query(x[i])
                new['near_' + k][i] = d
                new['p_near_' + k][i] = pe[j]
                if k == 'vide':
                    new['r_vide_near'][i] = np.concatenate([np.asarray(q['r_vide']) for q in T])[j]
                for a in (-20, -15, -10, 10, 15, 20):  # the same voids moved along the sky: what chance gives
                    y = surveys.xyz(
                        np.asarray(t['ra'][i]) + a, t['dec'][i], surveys.dist(np.asarray(t['z'][i]))
                    )
                    ok = p.outline.cover(y, 2 * s) >= 0.9
                    shifted[k].append(np.c_[cKDTree(c).query(y[ok])[0], np.asarray(t['r_eff'][i])[ok]])
    for k, v in new.items():
        t[k] = v
    t['slice'] = where
    ok = np.asarray(t['clear'])
    big = np.asarray(t['r_eff'], 'f8')
    g = lambda c: np.asarray(t[c], 'f8')
    sel = [
        ('all', ok),
        ('radius below 40', ok & (big < 40)),
        ('40 to 60', ok & (big >= 40) & (big < 60)),
        ('60 to 100', ok & (big >= 60) & (big < 100)),
        ('above 100', ok & (big >= 100)),
        ('LOWZ', ok & (t['sample'] == 'LOWZ')),
        ('CMASS', ok & (t['sample'] == 'CMASS')),
        ('chance noise < .0027', ok & (g('p_noise') < 0.0027)),
        ('chance noise > .0027', ok & (g('p_noise') >= 0.0027)),
    ]
    print(
        'clear of the edges by our rule: %d of %d. Edge distance below their radius: %d'
        % (ok.sum(), n, (g('edge_distance') < big).sum())
    )
    for tag, q in sel:
        line = (
            '%-21s %5d voids | galaxies within 20 %.3f of the mean, none at all %.3f | truly empty by the chances %.3f, above .5: %.3f, above .9: %.3f'
            % (
                tag,
                q.sum(),
                g('w20')[q].sum() / g('e20')[q].sum(),
                (g('n20')[q] == 0).mean(),
                g('p_empty')[q].mean(),
                (g('p_empty')[q] > 0.5).mean(),
                (g('p_empty')[q] > 0.9).mean(),
            )
        )
        for k in KINDS:
            line += ' | %s: within 15 %.3f, half a radius %.3f' % (
                k,
                (g('near_' + k)[q] < 15).mean(),
                (g('near_' + k)[q] < 0.5 * big[q]).mean(),
            )
        print(line)
    for k in KINDS:
        q = np.concatenate(shifted[k])
        print(
            'by chance %-5s: within 15 %.3f, half a radius %.3f (%d shifted voids)'
            % (k, (q[:, 0] < 15).mean(), (q[:, 0] < 0.5 * q[:, 1]).mean(), len(q))
        )
    q = ok & (g('near_vide') < 15)
    r = g('r_vide_near')[q] / big[q]
    print(
        'radius of the VIDE void over theirs, where within 15: median %.2f, 16%% to 84%%: %.2f to %.2f, within 20%%: %.3f (%d)'
        % (np.median(r), *np.quantile(r, [0.16, 0.84]), (np.abs(np.log(r)) < np.log(1.2)).mean(), q.sum())
    )
    t.write(folder + '/catalogs/BOSS_2017.fits', overwrite=True)


if __name__ == '__main__':
    main(sys.argv[1])
