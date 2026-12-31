"""Do DESI's voids at z = 0.8 to 1.1 have more matter in front of them than other places? In DESI's own mocks lost fibres take away almost a quarter of the lensing of these voids (cross.py: abacus against whole), and matter in front of them would
explain it. This looks for it with galaxies alone, in the mocks and in the real survey: the contrast of the nearer galaxies of the same survey on the sky, smoothed over one degree, at the voids of LRG+ELG, less the same at the voids of our
own mocks, which have nothing to do with these galaxies. Written on 31 December 2026, after the final reading. It changed no result.

    RULER=r00 SURVEYS=/data/surveys python front.py /data <work>"""

import os
import sys
import shutil
import numpy as np
import healpy as hp
import cross
import surveys
import mocks

NS, NAME, OWN = 256, 'LRG+ELG', [10 * p + v for p in range(3) for v in range(4)]
SMOOTH = np.exp(
    -0.5 * np.arange(701) * np.arange(1, 702) * (np.radians(1.0) / 2.355) ** 2
)  # one degree, full width at half maximum


def contrast(which, i, n, folder, work):
    """the contrast of the galaxies of sample n on the sky"""
    src = folder
    if which != 'real':
        src = work + '/front_%s%d' % (which, i)
        shutil.rmtree(src, ignore_errors=True)
        mocks.small(which, i, src, folder, set(surveys.SLICES[n][0]))
    M = [cross.crowd(surveys.load(n, c, src), np.ones(12 * 512**2)) for c in surveys.CAPS]
    if which != 'real':
        shutil.rmtree(src, ignore_errors=True)
    return hp.alm2map(
        hp.almxfl(hp.map2alm(sum(x[0] * x[2] / x[1] for x in M if x[1]), lmax=700, iter=0), SMOOTH),
        NS,
        pol=False,
    )


if __name__ == '__main__':
    folder, work = sys.argv[1:3]
    os.makedirs(work, exist_ok=True)
    places = lambda w, i: {k: cross.places(w, i, NAME, k, folder)[0] for k in ('large', 'small')}
    V = {i: places('r00', i) for i in OWN}
    for w, i in (('real', 0), ('abacus', 0), ('abacus', 1), ('r00', 0), ('r00', 10), ('r00', 20)):
        v = places(w, i)
        for n in ('LRG1', 'LRG2'):
            m = contrast(w, i, n, folder, work)
            at = lambda x: m[hp.vec2pix(NS, *x.T)].mean()
            for k in v:
                ref = np.array([at(V[j][k]) for j in OWN if w != 'r00' or j // 10 != i // 10])
                print(
                    '%-7s %2d: contrast of the galaxies of %s (z %.1f to %.1f) at the %d %s voids of %s: %+.4f +- %.4f'
                    % (
                        w,
                        i,
                        n,
                        *surveys.SLICES[n][1:],
                        len(v[k]),
                        k,
                        NAME,
                        at(v[k]) - ref.mean(),
                        ref.std(ddof=1),
                    ),
                    flush=True,
                )
