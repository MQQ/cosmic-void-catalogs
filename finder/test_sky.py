"""Do DESI's red and emission-line galaxies agree on the sky as they should? The product of their maps, in patches of the sky, real survey against mocks.

    python test_sky.py /data

Galaxies at different distances have nothing to do with each other, so there the product should vanish, but for DESI's fibres: a fibre that goes to a red galaxy is lost for an emission-line one. Each line
also gives the real product without DESI's weights against uneven imaging. The mocks have DESI's own weights of that kind (mocks.py imaging).
"""

import sys
import numpy as np
import healpy as hp
import fitsio
import surveys
import mocks
from concurrent.futures import ProcessPoolExecutor
from surveys import CAPS, pixel

F = sys.argv[1] if len(sys.argv) > 1 else '/data'
raw = F + '/raw/desi/%s_%s.fits'
FILES = {'LRG': 'LRG', 'ELG': 'ELG_LOPnotqso'}
half = surveys.halves()
RED = ((0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.1))
BLUE = ((0.8, 0.95), (0.95, 1.1), (1.1, 1.3), (1.3, 1.6))


def load(which, i, k):
    out = []
    for n, cap in enumerate(CAPS):
        if which == 'real':
            pl = np.load(F + '/small/%s_%s.npz' % (k, cap))['place'].astype('f8')
            d = fitsio.read(raw % (FILES[k], cap), columns=['RA', 'DEC', 'Z', 'WEIGHT', 'WEIGHT_SYS'])
            g = np.stack([d['RA'], d['DEC'], d['Z'], d['WEIGHT'], d['WEIGHT_SYS']]).astype('f8')
        else:
            g = mocks.galaxies_of(which, i, k, F)[n]
            g = np.concatenate([g[:4], g[3:4] * 0 + 1])
            pl = np.load(F + '/mocks/skies/abacus_%04d_%s.npz' % (i, k))['place'][n].astype('f8')
        out.append((g, pl))
    return out


def contrast(L, z, ns, raww=False):
    A = 12 * ns**2
    TO = hp.nest2ring(ns, hp.ring2nest(512, np.arange(12 * 512**2)) // (512 // ns) ** 2)
    D, E = np.zeros(A), np.zeros(A)
    for g, pl in L:
        g = g[:, (g[2] > z[0]) & (g[2] < z[1])]
        if g.shape[1] < 100:
            return None, None
        w = g[3] / (g[4] if raww else 1.0)
        at = half[pixel(g[0], g[1])]
        D += np.bincount(hp.ang2pix(ns, g[0], g[1], lonlat=True), w, A)
        for r in (0, 1):
            q = pl * (half == r)
            if q.sum() > 0 and (at == r).any():
                E += np.bincount(TO, q, A) * w[at == r].sum() / q.sum()
    return D, E


def one(job):
    which, i, ns = job
    L = {k: load(which, i, k) for k in ('LRG', 'ELG')}
    out = np.full((len(RED), len(BLUE), 2), np.nan)
    r = [contrast(L['LRG'], z, ns) for z in RED]
    for b, z in enumerate(BLUE):
        for v in (0, 1):
            D, E = contrast(L['ELG'], z, ns, bool(v))
            if D is None:
                continue
            for a, (d, e) in enumerate(r):
                if d is None:
                    continue
                ok = (e > 0.2 * np.median(e[e > 0])) & (E > 0.2 * np.median(E[E > 0]))
                w = np.sqrt(e[ok] / e[ok].mean() * E[ok] / E[ok].mean())
                x, y = d[ok] / e[ok] - 1, D[ok] / E[ok] - 1
                x -= (w * x).sum() / w.sum()
                y -= (w * y).sum() / w.sum()
                out[a, b, v] = (w * x * y).sum() / w.sum()
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(24) as ex:
        for ns in (64, 32, 16):
            q = [ex.submit(one, j) for j in [('real', 0, ns)] + [('imaged', i, ns) for i in range(25)]]
            q = np.array([x.result() for x in q]) * 1e4
            m, s = q[1:].mean(0), q[1:].std(0, ddof=1)
            print(
                'patches of %.1f degrees; product x 10^4 of red and emission-line maps'
                % np.degrees(hp.nside2resol(ns))
            )
            for a, x in enumerate(RED):
                for b, y in enumerate(BLUE):
                    print(
                        '  red %.2f-%.2f, emission-line %.2f-%.2f: real %+.2f, without imaging weights %+.2f'
                        % (*x, *y, q[0, a, b, 0], q[0, a, b, 1])
                        + (
                            ''
                            if np.isnan(m[a, b, 0])
                            else '; mocks %+.2f +- %.2f (%+.1f sigma)'
                            % (m[a, b, 0], s[a, b, 0], (q[0, a, b, 0] - m[a, b, 0]) / s[a, b, 0])
                        )
                    )
