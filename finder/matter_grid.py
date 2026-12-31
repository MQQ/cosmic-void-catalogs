"""The matter of the simulations lies on a grid of 5 Mpc/h (matter.py). How much of the lensing and the cooling that we expect from it does the grid take away? Written on 31 December 2026, after the final reading. It changed no result.
Matter goes to the nearest cell, and skymaps.py interpolates between cells: along each axis a wave k is weakened by sinc(k h / 2) cubed. And cross.py divides the maps by the window of their pixels, although skymaps.py takes the matter at the middle of a pixel and
not its mean: that gives back a little. Our filters say at which scales the signal of each sample lies. The amplitude is the measured signal over the expected one, so it is too high by what is missing.

    RULER=r00 python matter_grid.py /data"""

import sys
import numpy as np
import healpy as hp
import cross as C

H, L = 5.0, np.arange(C.LMAX + 1)
FAR = {
    'SDSS': 209,
    'BGS20': 479,
    'BGS': 785,
    'BOSS1': 1007,
    'BOSS2': 1578,
    'LRG1': 1337,
    'LRG2': 1749,
    'LRG+ELG': 2213,
}  # distance of the large voids of the real surveys, Mpc/h (harmonic mean)


def window(k):
    """what the grid leaves of a wave of length k that runs in any direction"""
    v = np.random.default_rng(1).normal(size=(400, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    return np.where(
        k < 0.5, np.mean([np.prod(np.sinc(k[:, None] * u * H / 2 / np.pi) ** 3, 1) for u in v], 0), 1.0
    )


if __name__ == '__main__':
    folder = sys.argv[1]
    high = {}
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
                        g = window((L + 0.5) / FAR[n])
                        a += W[i, j, c] * (s / g).sum()
                        b += W[i, j, c] * (s / g * pixel).sum()
                        mid += W[i, j, c] * L[np.argmax(np.cumsum(s) > 0.5)]
            high[what, n] = b
            print(
                '%s, %-8s half of the signal below multipole %4.0f; the amplitude is too high by %.1f%%, for the grid alone %.1f%%'
                % ({'kappa': 'lensing', 'isw': 'cooling'}[what], n, mid, 100 * (b - 1), 100 * (a - 1)),
                flush=True,
            )
    R = np.load(folder + '/cross/real_kappa.npz')
    for g in ('all', 'DESI', 'BOSS'):
        x = np.array([high['kappa', str(n)] for n in R[g + '_names']])
        print(
            'lensing, %s: %.3f instead of %.3f +- %.3f'
            % (
                g,
                (R[g + '_weights'] * np.array([R[str(n)][0] for n in R[g + '_names']]) / x).sum(),
                *R[g][:2],
            )
        )
