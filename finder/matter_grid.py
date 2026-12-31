"""The matter of the simulations lies on a grid of 5 Mpc/h (matter.py). How much of the lensing and the cooling around voids does the grid take away? Written on 31 December 2026, after the final reading of the real surveys.
Matter goes to the nearest cell, and skymaps.py interpolates between cells: along each axis a wave k is weakened by sinc(k h / 2) cubed. And cross.py divides the maps by the window of their pixels, although skymaps.py takes the matter at the middle of a pixel and
not its mean: that gives back a little. Our filters say at which scales the signal of each sample lies. The amplitude is the measured signal over the expected one, so without a correction it is too high by what is missing.
Version 1.1 of the results had no correction. Since version 1.2 cross.py has it (grid), for each kind and class of voids by its own scales. Here is its mean for each sample.

    RULER=r00 python matter_grid.py /data"""

import sys
import numpy as np
import healpy as hp
import cross as C

L = np.arange(C.LMAX + 1)

if __name__ == '__main__':
    folder = sys.argv[1]
    pixel = hp.pixwin(512, lmax=C.LMAX)
    for what in ('kappa', 'isw'):
        q = np.load(folder + '/cross/scatter_%s.npz' % what)
        for n in C.SAMPLES:
            X, use = C.rows(q, what, n)
            W = np.zeros(len(use))
            W[use] = C.total(X[:, use])[0]
            W = W.reshape(len(C.MAPS[what]), 2, -1)
            W /= W.sum()
            a = b = mid = 0.0
            for i, m in enumerate(C.MAPS[what]):
                f = C.Filter(m, folder)
                for j, k in enumerate(C.KINDS[:2]):
                    for c in np.flatnonzero(W[i, j]):
                        t = '%s_%s_%d_%s' % (n, k, c, what)
                        N = f.expect[t + '_number'].astype('f8')
                        s = (
                            (2 * L + 1)
                            * f.shape(n, k, c)[0]
                            * C.smooth((f.expect[t] * N[:, None]).sum(0) / N.sum())
                        )
                        s /= s.sum()
                        a += W[i, j, c] * (s * C.grid(n) / pixel).sum()
                        b += W[i, j, c] * (s * C.grid(n)).sum()
                        mid += W[i, j, c] * L[np.argmax(np.cumsum(s) > 0.5)]
            print(
                '%s, %-8s half of the signal below multipole %4.0f; without the correction the amplitude is too high by %.1f%%, for the grid alone %.1f%%'
                % ({'kappa': 'lensing', 'isw': 'cooling'}[what], n, mid, 100 * (b - 1), 100 * (a - 1)),
                flush=True,
            )
