import sys
import os
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree


def cmp(a, b, tag, r=1.0):
    a, b = Table.read(a), Table.read(b)
    X, Y = (np.stack([np.asarray(t[c], 'f8') for c in ('x_mpch', 'y_mpch', 'z_mpch')], 1) for t in (a, b))
    ca, cb = (np.asarray(t['clear'], bool) for t in (a, b))
    d = cKDTree(Y).query(X[ca])[0]
    e = cKDTree(X).query(Y[cb])[0]
    same = len(a) == len(b) and np.array_equal(X, Y)
    print(
        '%-34s old %6d (%6d clear), new %6d (%6d clear) | of the old clear ones %.4f within %g Mpc/h of a new one, of the new %.4f%s'
        % (
            tag,
            len(a),
            ca.sum(),
            len(b),
            cb.sum(),
            (d < r).mean(),
            r,
            (e < r).mean(),
            '  IDENTICAL' if same else '',
        )
    )


if __name__ == '__main__':
    A, B = sys.argv[1:3]
    for f in sorted(os.listdir(B)):
        if (
            f.endswith('.fits')
            and os.path.exists(A + '/' + f)
            and (len(sys.argv) < 4 or any(x in f for x in sys.argv[3].split(',')))
        ):
            cmp(A + '/' + f, B + '/' + f, f, 1.0)
