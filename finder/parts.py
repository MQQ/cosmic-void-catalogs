"""The lensing by our voids, taken apart: by angular scale, by hemisphere, and against the galaxies around the same voids.

    python parts.py make <work> /data     -> /data/cross/parts.npz   (after cross.py real kappa)
    python parts.py show /data

The total amplitude of a sample (cross.py) is the real lensing map times one map made of the voids: every void smoothed with the filter of its class. So each multipole l adds its own part, and the same void map times the map of the
galaxies says how empty of galaxies the voids are, seen in the same way as their lensing. For voids that follow the same rules as those of the simulations, both are 1 at every l.
"""

import sys
import os
import shutil
import numpy as np
import healpy as hp
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import surveys
import cross as C
import mocks
from surveys import CAPS
from growth import FIBRES, RULER

BANDS = ((40, 70), (70, 110), (110, 180), (180, 1200))
POLE = hp.ang2vec(192.85948, 27.12825, lonlat=True)
L = C.LMAX + 1
MAPS = C.MAPS['kappa']
HALF = ('both', 'north', 'south')


def parts(job):
    """for one list of voids: the contribution of each l to the sample's amplitude, in each real map, for all voids and for those of one hemisphere. own: with the map of this simulation, too. crowd: and with its galaxies"""
    which, i, n, folder, work, W = job
    sim = bool(work)
    out = np.zeros((len(HALF), len(MAPS), 3, L))
    s = 2 * np.arange(L) + 1
    alm = {}
    if sim or which == 'real':
        src = folder if which == 'real' else work + '/part%s%03d_%s' % (which, i, n)
        if sim:
            shutil.rmtree(src, ignore_errors=True)
            mocks.small(which, i, src, folder, set(surveys.SLICES[n][0]))
        P = [surveys.load(n, c, src) for c in CAPS]
        if sim:
            shutil.rmtree(src, ignore_errors=True)
            alm['own'] = C.own(i, folder, n, which=which)['kappa']
    for b, m in enumerate(MAPS):
        F = C.Filter(m, folder)
        if P if sim or which == 'real' else False:
            M = [C.crowd(p, F.use) for p in P]
            alm['crowd'] = hp.map2alm(sum(x[0] * x[2] / x[1] for x in M if x[1]), lmax=C.LMAX, iter=0)
        for h, half in enumerate(HALF):
            U = np.zeros(hp.Alm.getsize(C.LMAX), complex)
            for a, k in enumerate(C.KINDS[:2]):
                v, c, w, _ = C.places(which, i, n, k, folder)
                ok = F.use[hp.vec2pix(512, *v.T)]
                if h:
                    ok = ok & ((v @ POLE > 0) == (h == 1))
                for j in range(len(C.CUTS['kappa']) - 1):
                    o = ok & (c == j)
                    u = W.reshape(len(MAPS), 2, -1)[b, a, j]
                    if u and o.any():
                        f, e = F.shape(n, k, j)
                        U += (
                            u
                            / e
                            * hp.almxfl(
                                hp.map2alm(
                                    np.bincount(hp.vec2pix(C.NS, *v[o].T), minlength=12 * C.NS**2)
                                    / hp.nside2pixarea(C.NS)
                                    / o.sum(),
                                    lmax=C.LMAX,
                                    iter=0,
                                ),
                                f,
                            )
                        )
            out[h, b, 0] = s * hp.alm2cl(F.alm, U)
            if 'own' in alm:
                out[h, b, 1] = s * hp.alm2cl(alm['own'], U)
            if 'crowd' in alm:
                out[h, b, 2] = s * hp.alm2cl(alm['crowd'], U)
    return out


def make(folder, work, some=25):
    q = np.load(folder + '/cross/scatter_kappa.npz')
    W = {}
    for n in C.SAMPLES:
        X, use = C.rows(q, 'kappa', n)
        W[n] = np.zeros(len(use))
        W[n][use] = C.total(X[:, use])[0]
    J = (
        [('real', 0, n, folder, '', W[n]) for n in C.SAMPLES]
        + [(w, i, n, folder, '', W[n]) for n in C.SAMPLES for w, i in C.reference(n, some)]
        + [(C.sim(n), C.num(n, i), n, folder, work, W[n]) for n in C.SAMPLES for i in range(10)]
    )
    L = (
        [
            (w, p + 100 * d, n, folder, work, W[n])
            for w, D in (('abacus', 1), ('whole', 2))
            for d in range(D)
            for n in FIBRES
            for p in range(10)
        ]
        if RULER == 'r00'
        else []
    )
    with ProcessPoolExecutor(24, mp_context=get_context('spawn')) as ex:
        Q = list(ex.map(parts, J + L))
    N = len(C.SAMPLES)
    some = len(C.reference(C.SAMPLES[0], some))
    Q, V = Q[: len(J)], Q[len(J) :]
    V = np.array(V, 'f4').reshape(3, len(FIBRES), 10, *Q[0].shape) if L else np.zeros((3, 0))
    np.savez(
        folder + '/cross/parts.npz',
        real=np.array(Q[:N], 'f4'),
        mocks=np.array(Q[N : N * (some + 1)], 'f4').reshape(N, some, *Q[0].shape),
        sims=np.array(Q[N * (some + 1) :], 'f4').reshape(N, 10, *Q[0].shape),
        lost=V[0] - (V[1] + V[2]) / 2,
    )  # lost: what lost fibres do, from DESI's own mocks with and without them (the last two: two draws)


def show(folder):
    q = np.load(folder + '/cross/parts.npz')
    R, M, S = q['real'], q['mocks'], q['sims'].copy()
    g = np.load(folder + '/cross/galaxies.npz')
    full = lambda x, a=40, b=1200: x[..., a:b].sum(-1)  # real: (sample, half, map, what, l)
    if 'lost' in q.files:
        for a, n in enumerate(FIBRES if len(q['lost']) else ()):
            S[C.SAMPLES.index(n)] += q['lost'][a]  # our own surveys lose no galaxies, DESI does
    real = [[C.Filter(m, folder).shows.get(n, 1.0) * C.grid(n) for m in MAPS] for n in C.SAMPLES]
    S[:, :, :, :, 1] *= np.array(real)[
        :, None, None
    ]  # a real map shows a little more or less lensing, and has lost nothing to the grid of our matter
    E = S[:, :, :, :, 1].mean(1)
    G = S[:, :, :, :, 2].mean(1)
    l = np.arange(L)
    out = {}  # what the simulations expect: lensing and galaxies, (sample, half, map, l)
    for i, n in enumerate(C.SAMPLES):
        y = R[i, :, :, 0] - M[i, :, :, :, 0].mean(0)
        err = lambda h, a, b: full(M[i, :, h, :, 0], a, b).sum(1).std(ddof=1)
        amp = lambda h, a, b: (
            full(y[h], a, b).sum() / full(E[i, 0], a, b).sum(),
            err(h, a, b) / abs(full(E[i, 0], a, b).sum()),
        )
        print(
            '%-8s lensing at the voids: ' % n
            + ', '.join('%s %.2f ± %.2f' % (half, *amp(h, 40, 1200)) for h, half in enumerate(HALF))
            + ' | '
            + ', '.join('l %d-%d %.2f ± %.2f' % (a, b, *amp(0, a, b)) for a, b in BANDS)
        )
        x, t = g[n + '_real'], g[n + '_sims']
        band = []
        for a, b in BANDS:  # the lensing at the galaxies, with the best weights within the band
            o = (l >= a) & (l < min(b, 400))
            num = den = var = 0
            for m in range(len(MAPS)):
                P = C.smooth(t[:, m, 0].mean(0)) * real[i][m]
                c = C.smooth(g['power'][m], 0.05)
                F = np.where(o, P / c / C.smooth(x[m, 1], 0.05), 0)
                num += ((2 * l + 1) * F * x[m, 0]).sum()
                den += ((2 * l + 1) * F * P).sum()
                var += ((2 * l + 1) * c * x[m, 1] * F**2).sum()
            band.append((num / den, var**0.5 / den))
        w = np.array([full(E[i, 0], a, b).sum() for a, b in BANDS])
        w = w / w.sum()
        band = np.array(band)
        same = (w @ band[:, 0], (w**2 @ band[:, 1] ** 2) ** 0.5)
        void = lambda z: full(z[i, :, 0, :, 2]).sum(1) if z.ndim == 6 else full(z[i, 0, :, 2]).sum()
        c = void(R) / void(S).mean()
        sc = void(S).std(ddof=1) / void(S).mean()
        out[n] = np.array([*amp(0, 40, 1200), *same, c, sc])
        print(
            '         lensing at the galaxies: '
            + ', '.join('l %d-%d %.2f ± %.2f' % (a, b, *v) for (a, b), v in zip(BANDS, band))
            + ' | with the scales of the voids %.2f ± %.2f | galaxies around the voids, seen through the same filter: %.3f ± %.3f; by scale '
            % (*same, c, sc)
            + ' '.join(
                '%.2f' % (full(R[i, 0, :, 2], a, b).sum() / full(G[i, 0], a, b).sum()) for a, b in BANDS
            )
        )
    np.savez(folder + '/cross/parts_show.npz', **out)


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        make(sys.argv[-1], sys.argv[2])
    show(sys.argv[-1])
