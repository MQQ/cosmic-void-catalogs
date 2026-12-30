"""Tables for spaces.py: spaces_table.py [b for the bright galaxies]. Errors come from leaving one universe out."""

import sys
import glob
import os
import numpy as np
from paths import *
from spaces import E
from ap_read import xi, s as DIST

D = SPACE + 'bright/' if 'b' in sys.argv[1:] else SPACE
fs = sorted(glob.glob(D + 'U*_?.npz'))
Z = [dict(np.load(f)) for f in fs]
U = np.array([os.path.basename(f)[:4] for f in fs])
US = sorted(set(U))
print(len(fs), 'runs from', len(US), 'universes')
K = [k for k in 'boss vide videC grid own own0.6 exodus'.split() if k + '|N' in Z[0]]
NAME = dict(
    boss='VIDE, cuts of 2016',
    vide='VIDE',
    videC='VIDE, emptiest point',
    grid='REVOLVER grid',
    own='ours, large',
    exodus='spheres (exodus)',
)
NAME['own0.6'] = 'ours, small'


def ratio(S):
    """the ellipsoid whose axis ratio equals the one measured inside it"""
    f = 0.5 * np.log(2 * S[:, 0] / S[:, 1]) - np.log(E)
    k = np.where((f[:-1] < 0) & (f[1:] >= 0))[0]
    if not len(k):
        return np.nan
    k = k[np.argmin(abs(k - len(E) // 2))]
    t = f[k] / (f[k] - f[k + 1])
    return np.exp(np.log(E[k]) + t * np.log(E[k + 1] / E[k]))


def stat(g):
    """value from all runs together, error from leaving one universe out"""
    a = g(np.ones(len(Z), bool))
    j = np.array([g(U != u) for u in US])
    return a, np.sqrt((len(US) - 1) / len(US) * np.nansum((j - np.nanmean(j, 0)) ** 2, 0))


def shape(key, w):
    S = np.array([z[key][w].sum(0) for z in Z])
    return stat(lambda m: ratio(S[m].sum(0)))


print(
    'reconstruction: correlation with the true displacements %.2f; rms displacement %.2f Mpc/h, %.2f after it; satellites %.3f'
    % tuple(np.mean([z['recon'] for z in Z], 0))
)
C = (
    ('rr', 'real, real'),
    ('rz', 'real, redshift'),
    ('zr', 'redshift, real'),
    ('zz', 'redshift, redshift'),
    ('pp', 'undone, undone'),
    ('ss', 'redshift + sat.'),
)
for ap, t in (('own', '0.7 of each void\'s own radius'), ('20', '20 Mpc/h')):
    for w, s in ((slice(0, 5), 'all voids'), (slice(0, 3), '2,000 largest')):
        print(
            '\nSHAPE OF THE STACK, along over across the line of sight, within '
            + t
            + ', '
            + s
            + '. Columns: where the voids were found, where the galaxies are\n%-22s' % ''
            + ''.join('%21s' % c[1] for c in C)
        )
        for k in K:
            print(
                '%-22s' % NAME[k] + ''.join('%13.3f (%.3f)' % shape(f'{k}|{c}|S{ap}', w) for c, _ in C),
                flush=True,
            )
print(
    '\nQUADRUPOLE of the void-galaxy correlation for voids found in redshift space and galaxies at their true places, all voids. Above 0 means squashed\n%-22s'
    % 'distance, Mpc/h'
    + ''.join('%14d' % d for d in DIST[:8])
)
n = [os.path.getsize(f'{UNI}{u}_{"b" if "b" in sys.argv[1:] else "g"}1.f32') // 24 / 1024.0**3 for u in U]
for k in K:
    Q = np.array(
        [
            xi(z[k + '|zr|p'].astype('f8').sum((0, 1)), z[k + '|zr|n'].astype('f8').sum((0, 1)), m)[
                len(DIST) :
            ]
            for z, m in zip(Z, n)
        ]
    )
    m, e = stat(lambda q: Q[q].mean(0))
    print('%-22s' % NAME[k] + ''.join('%7.3f (%.3f)' % (a, b) for a, b in zip(m[:8], e[:8])))
print(
    '\nTHE SAME GALAXIES IN TWO SPACES: share of the 1,000 largest voids of the first that lie within 15 Mpc/h of one of the 2,000 largest of the second, and number of voids'
)
print(
    '%-22s%18s%18s%18s%18s%18s   voids: real, redshift, undone'
    % ('', 'redshift in real', 'real in redshift', 'undone in real', 'real in undone', 'sat. in redshift')
)
for k in K:
    A = np.array([z[k + '|again'] for z in Z])
    m, e = stat(lambda q: A[q].mean(0))
    N = np.mean([z[k + '|N'] for z in Z], 0)
    print(
        '%-22s' % NAME[k]
        + ''.join('%10.3f (%.3f)' % (a, b) for a, b in zip(m, e))
        + '   %d %d %d' % tuple(N[[0, 1, 2]])
    )
print('\nTRULY EMPTY, 1,000 largest, voids found in real space, redshift space, after undoing')
for k in K:
    A = np.array([z[k + '|empty'] for z in Z])
    m, e = stat(lambda q: A[q].mean(0))
    print('%-22s' % NAME[k] + ''.join('%10.3f (%.3f)' % (a, b) for a, b in zip(m[:3], e[:3])))
