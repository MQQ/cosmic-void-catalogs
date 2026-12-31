"""The most extreme voids of each survey against those of the mocks. The largest voids of a survey are the first thing that a wrong picture of gravity or of the first fluctuations would change.

    python extremes.py /data        -> prints the tests and the ten largest voids of each sample, writes /data/extremes.npz

For the voids clear of the edges of each sample: the radius of the largest (r_half, the sphere with half the expected galaxies), the number above the radius that ten voids of a mean mock exceed (for as many voids as the
survey has, because some mocks cover less sky), and the lowest number of galaxies
in spheres of 30 and 44 Mpc/h, as a share of the expected number. The share of the mocks that are at least as extreme is given for each: 0.5 is typical, below 0.01 or above 0.99 would be news. Mocks: BOSS's own for BOSS, the EZmocks for DESI
beyond z = 0.1, and the AbacusSummit mocks for everything (for SDSS and BGS20 there are no others)."""

import sys
import os
import glob
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from astropy.table import Table
from surveys import CAPS

SAMPLES = ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'BOSS2', 'LRG1', 'LRG2', 'LRG+ELG')


def read(job):
    """radius, and galaxies over expected in two spheres, of the clear voids of one list"""
    d, n, k = job
    out = []
    for c in CAPS:
        f = '%s/%s_%s_%s.fits' % (d, n, c, k)
        if os.path.exists(f):
            t = Table.read(f)
            q = np.asarray(t['clear'])
            out.append(
                np.stack(
                    [
                        np.nan_to_num(np.asarray(t['r_half'], 'f8')),
                        *(
                            (np.asarray(t['w%d' % r], 'f8') + 0.5) / (np.asarray(t['e%d' % r], 'f8') + 0.5)
                            for r in (30, 44)
                        ),
                        np.asarray(t['ra']),
                        np.asarray(t['dec']),
                        np.asarray(t['z']),
                    ],
                    1,
                )[q]
            )
    return np.concatenate(out) if out else np.zeros((0, 6))


def numbers(x, cut):
    return np.array(
        [x[:, 0].max(), (x[:, 0] > cut).sum(), -x[:, 1].min(), -x[:, 2].min()]
    )  # larger means more extreme


if __name__ == '__main__':
    folder = sys.argv[-1]
    save = {}
    with ProcessPoolExecutor(min(48, os.cpu_count() // 2)) as ex:
        for k in ('large', 'small'):
            for n in SAMPLES:
                real = read((folder + '/catalogs', n, k))
                sets = {'BOSS1': ('patchy', 'thin'), 'BOSS2': ('patchy', 'thin')}.get(
                    n, ('abacus',) if n in ('SDSS', 'BGS20') else ('ez', 'abacus')
                )
                for w in sets:
                    D = [
                        d
                        for d in sorted(glob.glob(folder + '/mocks/%s/*' % w))
                        if os.path.exists(d + '/%s_NGC_%s.fits' % (n, k))
                    ]
                    M = list(ex.map(read, [(d, n, k) for d in D], chunksize=2))
                    pool = np.sort(np.concatenate([m[:, 0] for m in M]))[::-1]
                    cut = pool[10 * len(M)]
                    R = numbers(real, cut)
                    S = np.array([numbers(m, cut) * [1, len(real) / len(m), 1, 1] for m in M])
                    p = ((S >= R).sum(0) + 1) / (len(S) + 1)
                    sg = np.array([1, 1, -1, -1])
                    save['%s_%s_%s' % (n, k, w)] = np.vstack([R, S]) * sg
                    print(
                        '%-8s %-5s against %3d %-6s | largest %5.1f Mpc/h, mocks %5.1f (%5.1f to %5.1f), %.2f of them as large | above %4.1f Mpc/h: %3d, mocks %4.1f ± %4.1f, p %.2f | emptiest 30 Mpc/h: %.3f, mocks %.3f, p %.2f | emptiest 44 Mpc/h: %.3f, mocks %.3f, p %.2f'
                        % (
                            n,
                            k,
                            len(S),
                            w,
                            R[0],
                            np.median(S[:, 0]),
                            *np.quantile(S[:, 0], (0.16, 0.84)),
                            p[0],
                            cut,
                            R[1],
                            S[:, 1].mean(),
                            S[:, 1].std(ddof=1),
                            p[1],
                            -R[2],
                            -np.median(S[:, 2]),
                            p[2],
                            -R[3],
                            -np.median(S[:, 3]),
                            p[3],
                        ),
                        flush=True,
                    )
                if k == 'large':
                    o = np.argsort(-real[:, 0])[:3]
                    print(
                        '         the largest three: '
                        + '; '.join(
                            'ra %.1f dec %+.1f z %.3f, %.1f Mpc/h' % (*real[i, 3:], real[i, 0]) for i in o
                        )
                    )
    np.savez(folder + '/extremes.npz', **save)
