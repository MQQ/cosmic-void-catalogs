"""Are the matter files (matter.py) what their names say? Each is put together from 34 pairs of files that cover a slice of the box each. All redshifts of a simulation start from the same waves, so between two of them
the matter must have grown by the same factor in every slice. If a slice came from another redshift, its factor would be off by 15% or more.

    python test_matter.py /data [0-9]"""

import sys
import glob
import os
import numpy as np


def coarse(f):
    """the contrast in cells of 20 Mpc/h, which is still nearly linear. First axis: x"""
    d = np.load(f)['delta']
    k = d.shape[0] // 100
    return d.reshape(100, k, 100, k, 100, k).mean((1, 3, 5), dtype='f8')


def growth(z, om=0.3152):
    """growth factor of the assumed universe, any units"""
    a = np.linspace(1e-3, 1 / (1 + z), 4001)
    E = np.sqrt(om / a**3 + 1 - om)
    y = 1 / (a * E) ** 3
    return E[-1] * float(((y[1:] + y[:-1]) / 2 * np.diff(a)).sum())


def main(folder, phases):
    worst = 0
    for p in phases:
        F = sorted(glob.glob(folder + '/matter/ph%03d_z*.npz' % p))
        D = {os.path.basename(f)[6:-4]: coarse(f) for f in F}
        names = sorted(D)
        for a, b in zip(names[1:], names[:-1]):
            A, B = D[a], D[b]
            s = np.array(
                [(A[i : i + 3] * B[i : i + 3]).sum() / (A[i : i + 3] ** 2).sum() for i in range(0, 99, 3)]
            )
            r = (A * B).sum() / np.sqrt((A**2).sum() * (B**2).sum())
            m = np.median(s)
            worst = max(worst, abs(s / m - 1).max())
            z = lambda n: float(n.split('_')[0][1:])
            print(
                'phase %d, %s over %s: growth %.3f (linear theory %.3f), in 33 slices %.3f to %.3f, correlation %.4f'
                % (p, b, a, m, growth(z(b)) / growth(z(a)), s.min(), s.max(), r),
                flush=True,
            )
    print('largest deviation of a slice from the others: %.1f%%' % (100 * worst))


if __name__ == '__main__':
    a, _, b = (sys.argv[2:] + ['0-9'])[0].partition('-')
    main(sys.argv[1], range(int(a), int(b or a) + 1))
