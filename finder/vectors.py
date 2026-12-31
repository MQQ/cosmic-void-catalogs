"""The numbers behind growth and geometry in one small file, with everything that a fit needs: what was measured around the voids of each sample, what our own mocks expect there, how that answers to a change, and the covariance.
So the fit can be made again in a second, or with another model.

    python vectors.py /data growth_fit.npz     needs growth/real.npz (growth.py real) and the lists and stacks of the mocks. It stops if its weights don't give the fits of growth.py

names and distance hold for all samples: the five parameters (growth.py explains them), and the middle of the eight shells in Mpc/h. For each sample, such as LRG2:
    LRG2|data         34 numbers: the galaxies around the large voids over those expected, less 1, in the eight shells (monopole), their squash along the line of sight in the same shells (quadrupole), both for the small voids,
                      and the mean shape of the single large and of the single small voids
    LRG2|expected     the same numbers from our own mocks, corrected for what these lack
    LRG2|answers      the change of the 34 numbers for a change of each parameter by 1: array (5, 34)
    LRG2|covariance   of one survey: the scatter of the fast mocks, and what other recipes for the galaxies change: array (34, 34)
    LRG2|weights      array (5, 34). The fit is weights @ (data - expected) + (1, 0, 0, 0, 0)
    LRG2|fit, |error  what growth.py gives. The errors of the paper are larger: cosmology.py adds that of other universes, and the part from the test set
"""

import sys
import numpy as np
import growth


def one(n, folder, G, out, workers=16):
    k, S = n + '|main|', growth.Sample(n, folder, workers)
    r = growth.Reader(S, growth.CHOICES['main'])
    W = r.A @ r.T @ r.I
    x, ref = G[k + 'x'], r.ref
    fit = W @ (x - ref) + r.one
    for name, a, b in (
        ('expected', ref, G[k + 'mean']),
        ('answers', r.T, G[k + 'answers']),
        ('fit', fit, G[k + 'fit']),
    ):
        if not np.allclose(a, b, rtol=1e-7, atol=1e-9):
            sys.exit(
                '%s: other numbers for %s than in growth.py, by up to %.2g' % (n, name, np.abs(a - b).max())
            )
    C = np.linalg.inv(r.I)
    C = (C + C.T) / 2
    out.update(
        {
            n + '|' + q: v
            for q, v in dict(
                data=x, expected=ref, answers=r.T, covariance=C, weights=W, fit=fit, error=G[k + 'error']
            ).items()
        }
    )
    out['names'] = np.array(r.names)
    out['distance'] = (np.arange(r.q['far']) + 0.5) * r.q['step'] * 3.0
    print(
        '%-8s %d fast mocks, %d of our own. The fit again: b %.4f, e %+.4f'
        % (n, len(r.M), len(r.new), *fit[:2]),
        flush=True,
    )


if __name__ == '__main__':
    folder, target = sys.argv[1:3]
    G = np.load(folder + '/growth/real.npz')
    out = {}
    for n in growth.SAMPLES:
        one(n, folder, G, out)
    np.savez_compressed(target, **out)
