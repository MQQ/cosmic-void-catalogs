"""What BOSS's lost galaxies change. Two fibers can't be closer than 62 arcseconds, and some spectra give no redshift. BOSS's catalog gives the weight of each lost galaxy to its neighbor on the sky. Our own mocks lose none
(recipes.py). Here the 40 mocks of BOSS (set r00) lose as many as BOSS did, in the same way, and everything is measured again. Made on 30 December 2026, after the real surveys had been read: a test of the method, and no part of it.

    python lost.py make /data <surveys>              <surveys>/r00/0000_BOSS.npz ...  ->  <surveys>/d90/0000_BOSS.npz ... A lost galaxy moves to the place and redshift of its neighbor, which is the same as giving it the weight
    SURVEYS=<surveys> FLAT=64 ONLY=BOSS1,BOSS2 python job.py d90 0 <work> <out> novide        the voids of each, 0-3, 10-13, ... 90-93 (<out> holds the folder small)
    python lost.py read /data/flat64 <out>/flat64    growth and stretch: d90 less r00, read with the final method (RULER=r00)
    ln -s d90 <out>/mocks/r90; python truth.py own r90 <out>       the true matter around the voids of the usual maps (job.py without FLAT). truth.py knows BOSS's samples only in sets called c, r or u
    python lost.py chance /data <out>                does the chance of being truly empty hold?"""

import os
import sys
import numpy as np
from scipy.spatial import cKDTree

SEP = 62.0
E = np.linspace(0.2, 0.75, 12)


def sky(ra, dec):
    a, b = np.radians(ra.astype('f8')), np.radians(dec.astype('f8'))
    return np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], 1)


def shares(folder):
    """by redshift: for each galaxy of BOSS's catalog, how many lost neighbors (fibers) and how many failed redshifts it stands for"""
    import astropy.io.fits as pf

    q = []
    for c in ('North', 'South'):
        with pf.open(folder + '/raw/boss/%s.fits.gz' % c, memmap=False) as h:
            d = h[1].data
            k = (d['Z'] > E[0]) & (d['Z'] < E[-1])
            q.append(np.stack([np.asarray(d[x][k], 'f8') for x in ('Z', 'WEIGHT_CP', 'WEIGHT_NOZ')]))
    q = np.concatenate(q, 1)
    i = np.digitize(q[0], E[1:-1])
    n = np.bincount(i, minlength=11)
    return [np.bincount(i, q[j] - 1, 11) / n for j in (1, 2)]


def lose(x, fibers, failed, rng):
    """x: ra, dec, z and the redshift without the galaxy's motion. Returns the same number of galaxies, the lost ones at the place of the neighbor that stands for them"""
    n = x.shape[1]
    u = sky(x[0], x[1])
    t = cKDTree(u)
    to = np.arange(n)
    bin_ = np.digitize(x[2], E[1:-1])
    P = t.query_pairs(2 * np.sin(np.radians(SEP / 3600) / 2), output_type='ndarray')
    flip = rng.random(len(P)) < 0.5
    P[flip] = P[flip, ::-1]
    there = np.bincount(bin_, minlength=11)  # pairs: the first stays, the second is lost
    rate = np.clip(fibers * there / np.maximum(np.bincount(bin_[P[:, 0]], minlength=11), 1), 0, 1)
    u01 = rng.random(len(P))
    gone = np.zeros(n, bool)
    for a, b in P[(u01 < rate[bin_[P[:, 0]]])][rng.permutation(int((u01 < rate[bin_[P[:, 0]]]).sum()))]:
        if not gone[a] and not gone[b]:
            gone[b] = True
            to[b] = a
    f = np.flatnonzero(~gone & (rng.random(n) < failed[bin_]))
    keep = ~gone
    keep[f] = False
    k = np.flatnonzero(keep)
    to[f] = k[cKDTree(u[k]).query(u[f])[1]]
    gone[f] = True
    while (to[to] != to).any():
        to = to[to]
    return x[:, to], gone


def make(folder, out):
    import glob

    fibers, failed = shares(folder)
    os.makedirs(out + '/d90', exist_ok=True)
    print('BOSS, lost to fibers by redshift:', np.round(fibers, 4), '| failed:', np.round(failed, 4))
    for f in sorted(glob.glob(out + '/r00/00*_BOSS.npz')):
        q = np.load(f)
        n = q['n']
        i = int(os.path.basename(f)[:4])
        rng = np.random.default_rng(9000 + i)
        x, g = zip(*(lose(y, fibers, failed, rng) for y in np.split(q['x'], [n[0]], 1)))
        np.savez(out + '/d90/' + os.path.basename(f), x=np.concatenate(x, 1), n=n)
        print(i, 'lost %.4f' % np.concatenate(g).mean(), flush=True)


def read(folder, new):
    """the same observers with and without the losses, through the weights of the final method"""
    import growth

    for n in ('BOSS1', 'BOSS2'):
        S = growth.Sample(n, folder, workers=int(os.environ.get('NT', 8)))
        r = growth.Reader(S, growth.CHOICES['main'])
        f = r.scatter()
        err = r.error(f)
        ids = [i for i in S.N if os.path.exists(new + '/mocks/d90/%04d/%s_SGC_small.npz' % (i, n))]
        g = {}
        for i in ids:
            a, b = (growth.vector(growth.grab((w, i, n, d)), r.q) for w, d in (('r00', folder), ('d90', new)))
            g.setdefault(i // 10, []).append(r(b, r.ref)[0] - r(a, r.ref)[0])
        d = np.array([np.mean(v, 0) for v in g.values()])
        m, s = d.mean(0), d.std(0, ddof=1) / len(d) ** 0.5
        print(
            '%s: what the losses change in %d mocks of %d simulations: growth %+.4f ± %.4f (in units of the simulation\'s; error of the survey %.3f), stretch %+.5f ± %.5f (error %.4f), clustering %+.4f ± %.4f, random motion %+.3f ± %.3f | %d fast mocks for the weights'
            % (n, len(ids), len(d), m[0], s[0], err[0], m[1], s[1], err[1], m[2], s[2], m[4], s[4], len(r.M)),
            flush=True,
        )


def chance(folder, new):
    import truth
    import glob

    C = truth.chances(folder)
    for n in truth.THIN:
        for k in ('large', 'small'):
            R = {}
            for w, d in (('r00', folder), ('r90', new)):
                P, Y = [], []
                for f in sorted(glob.glob(new + '/mocks/r90/00*/truth.npz')):
                    j = int(f.split('/')[-2])
                    T = np.load(d + '/mocks/%s/%04d/truth.npz' % (w, j))
                    for m, c, kk, t in truth.lists(d, j, (w,)):
                        if m == n and kk == k:
                            ok = np.asarray(t['clear'])
                            P.append(C[k][n](truth.clues(t)[ok]))
                            Y.append(T['%s_%s_%s_rank20' % (n, c, k)][ok] < 0.1)
                R[w] = truth.report('%s, %s, %s' % (n, k, w), np.concatenate(P), np.concatenate(Y))


if __name__ == '__main__':
    dict(make=make, read=read, chance=chance)[sys.argv[1]](*sys.argv[2:])
