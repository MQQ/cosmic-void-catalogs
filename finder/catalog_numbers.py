"""The numbers in the documentation of the catalogs, from the finished lists of the real surveys.

python catalog_numbers.py <folder with large.fits, small.fits, vide.fits> [the same for the flat maps]"""

import sys
import numpy as np
from astropy.table import Table
import surveys

KINDS = ('large', 'small', 'vide')
say = lambda n: format(int(round(n)), ',')


def lists(folder):
    T = {
        k: Table.read(folder + '/%s.fits' % k)
        for k in KINDS
        if k != 'vide' or not folder.rstrip('/').endswith('flat/real')
    }
    Q = {}
    for k, t in T.items():
        c = np.asarray(t['clear']).astype(bool)
        p = np.asarray(t['p_empty'], 'f8')
        f = np.asarray(t['primary']).astype(bool)
        n = np.asarray(t['sample']).astype(str)
        Q[k] = c, p, f, n
        print(
            '%-5s %s in all, %s clear of the edges, counted once %s | truly empty, from the sum of the chances: %s | version %s'
            % (k, say(len(t)), say(c.sum()), say((c & f).sum()), say(p[c].sum()), t.meta.get('VERSION'))
        )
    print()
    for n in surveys.SLICES:
        if n in Q['large'][3]:
            print(
                '| `%s` | ' % n
                + ' | '.join(
                    '%s (%.0f%%)' % (say((q[0] & (q[3] == n)).sum()), 100 * q[1][q[0] & (q[3] == n)].mean())
                    for q in Q.values()
                )
                + ' |'
            )
    return T


T = lists(sys.argv[1])
print()
if len(sys.argv) > 2:
    lists(sys.argv[2])
