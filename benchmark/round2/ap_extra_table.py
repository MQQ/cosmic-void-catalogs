"""The same errors as ap_table.py for the extra runs: other smoothing lengths (ap2), one common radius (ap3), density split with less smoothing (ap4).
SMIN=24 ap_extra_table.py uses only separations above 24 Mpc/h."""

import os
import glob
import sys
import numpy as np
import ap_table as F
from ap_read import *


def runs(dirs):
    out = []
    fs = sorted(glob.glob(O + 'U*_2.npz'))
    for f in fs:
        g = [f.replace('/ap/', '/%s/' % d) for d in dirs]
        if all(map(os.path.exists, g)):
            r = Run(f)
            for q in g:
                r.z.update(np.load(q))
            out.append((f, r))
    return out


T1, e = F.T1, F.e
BINS = ([F.AL], 'all'), ([T1, e(2), (0, 0, 0, 1, 1)], '3 size bins')
SP = (([e(0), e(1), e(3), e(4)], 'all fifths'),)


def table(title, dirs, items):
    R = runs(dirs)
    if len(R) < 4:
        print(title, 'only', len(R), 'runs')
        return
    F.R = [r for _, r in R]
    F.U = np.array([os.path.basename(f)[:4] for f, _ in R])
    F.US = sorted(set(F.U))
    G = F.data('gal', 'z', [(1,)])
    print('\n%s: %d runs' % (title, len(R)))
    for k, nm in items:
        for sels, lab in (SP if k.startswith('split') else BINS):
            X = F.data(k, 'z', sels)
            a, ae, sc = F.err(X, scatter=True)
            jz, je, _ = F.err(F.joint(G, X))
            print(
                '%-40s %-12s | stretch %5.2f (%.2f) scatter %5.2f growth %5.1f (%.1f) | with pairs: stretch %.2f (%.2f) growth %4.1f | kept %.2f'
                % (
                    nm,
                    lab,
                    100 * a[0],
                    100 * ae[0],
                    100 * sc,
                    100 * a[1],
                    100 * ae[1],
                    100 * jz[0],
                    100 * je[0],
                    100 * jz[1],
                    F.resp(X),
                ),
                flush=True,
            )


if __name__ == '__main__':
    table(
        'SMOOTHING LENGTH of our finder, in galaxy spacings',
        ['ap2'],
        [
            ('own0.3', '0.3'),
            ('own0.45', '0.45'),
            ('own0.6', '0.6'),
            ('own0.8', '0.8'),
            ('own', '1.0'),
            ('own1.5', '1.5'),
        ],
    )
    table(
        'ONE COMMON RADIUS (sphere at half the mean density) instead of each finder\'s own',
        ['ap3'],
        [
            ('vide', 'VIDE, own radius'),
            ('videh', 'VIDE, common radius'),
            ('videC', 'VIDE emptiest point, own'),
            ('videCh', 'VIDE emptiest point, common'),
            ('grid', 'REVOLVER grid, own'),
            ('gridh', 'REVOLVER grid, common'),
            ('own', 'ours, own'),
            ('own1.0h', 'ours, common'),
            ('own0.6', 'ours 0.6, own'),
            ('own0.6h', 'ours 0.6, common'),
            ('exodus', 'spheres, own'),
            ('exodush', 'spheres, common'),
        ],
    )
    table(
        'DENSITY SPLIT with less smoothing',
        ['ap4'],
        [('split', '1.0'), ('split0.8', '0.8'), ('split0.6', '0.6'), ('split0.45', '0.45')],
    )
