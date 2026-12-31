"""Is BOSS's catalog the reason why the CMB is lensed too weakly at its voids and galaxies? BOSS and DESI's red galaxies see the same sky at z = 0.4 to 0.75. There both must show the same lensing: the matter is the same, and so is the noise of the lensing maps.

    python same_sky.py mocks <work> /data     our own mocks (recipes.py), in which one observer sees both samples in the same matter: does the comparison return 1, 1 and no difference, and how precise is it? No real galaxy or void is read     -> /data/cross/same_sky_mocks.npz
    python same_sky.py real /data             the real surveys, once     -> /data/cross/same_sky.npz
    python same_sky.py expect /data           prints the first again
    python same_sky.py show /data             prints the second again

Galaxies: n is the number of galaxies that a survey should have at a place and distance. There a galaxy of the one survey counts n' / (n + n'), with the n' of the other survey. So both should have the same number everywhere, and their maps are of the same matter with the same
weights. They differ in how strongly the galaxies follow the matter, which our mocks know, and in chance. Each map times a map of the lensing, over the same in the mocks, is the amplitude A. The angular scales count as for the voids (parts.py). Lost fibres change what we expect of DESI's
galaxies, as in cross.py. The level is that of the mocks' galaxies on the real maps of the lensing.
Voids: those of our lists on the common sky and at the same distances, read as in cross.py, each with the inverse square of its noise.
The maps of the galaxies: do both surveys see the same structures, and as strongly as in the mocks?

Rules, written down before the real surveys were read for this. The method passes if the mocks return 1 for both surveys and no difference, within two errors. What counts is the difference at the galaxies between z = 0.4 and 0.75. BOSS's catalog is the reason if the difference is more
than 2.5 errors below zero. It is not if the difference is within 1.5 errors of zero, and one of 0.2, about what BOSS's galaxies lack in our main measurement, would have been above 2.5 errors. Everything else stays open. The parts in redshift, the scales, the voids and the maps of the
galaxies are looked at, but decide nothing."""

import sys
import os
import shutil
import numpy as np
import healpy as hp
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from scipy.spatial import cKDTree
from scipy.stats import chi2
import surveys
import mocks
import cross as C
from surveys import CAPS, BIN

PAIR = ('BOSS', 'LRG')
PARTS = {'z = 0.4 to 0.75': (0.4, 0.75), 'z = 0.4 to 0.6': (0.4, 0.6), 'z = 0.6 to 0.75': (0.6, 0.75)}
LISTS = {'BOSS': ('BOSS1', 'BOSS2'), 'LRG': ('LRG1', 'LRG2')}
NS = 512
PIX = 12 * NS**2
TOP = 400
l = np.arange(TOP + 1)
BANDS = ((40, 70), (70, 110), (110, 180), (180, TOP + 1))
MAPS = C.MAPS['kappa']


def density(s, px, d):
    """galaxies per (Mpc/h)^3 that this survey should have in these pixels at these distances"""
    u = d / BIN - 0.5
    i = u.astype(int)
    u = u - i
    r = s['region'][px]
    return s['place'][px].astype('f8') * ((1 - u) * s['dens'][r, i] + u * s['dens'][r, i + 1])


def crowds(src, reach):
    """on the sky that both surveys cover: the weighted galaxies (survey, cap, pixel), how many there should be (cap, pixel), the squares of the weights (survey, cap), and which share of BOSS's galaxies DESI has, too, with their part in the product of both maps"""
    M, T, Q, same, N = np.zeros((2, 2, PIX)), np.zeros((2, PIX)), np.zeros((2, 2)), np.zeros(2), 0
    d0, d1 = surveys.dist(np.array(reach))
    for c, cap in enumerate(CAPS):
        S = [dict(np.load(src + '/small/%s_%s.npz' % (k, cap))) for k in PAIR]
        both = np.flatnonzero((S[0]['place'] > 0) & (S[1]['place'] > 0))
        G, W = [], []
        for d in np.arange(d0 + 1.25, d1, 2.5):
            a, b = (density(s, both, np.full(len(both), d)) for s in S)
            T[c, both] += hp.nside2pixarea(NS) * d * d * 2.5 * a * b / np.maximum(a + b, 1e-30)
        for k, s in enumerate(S):
            g = s['g'].astype('f8')
            d = surveys.dist(g[2])
            px = surveys.pixel(g[0], g[1])
            o = (d > d0) & (d < d1) & (S[0]['place'][px] > 0) & (S[1]['place'][px] > 0)
            g, d, px = g[:, o], d[o], px[o]
            n = [density(q, px, d) for q in S]
            w = g[3] * n[1 - k] / np.maximum(n[0] + n[1], 1e-30)
            G.append(g)
            W.append(w)
            M[k, c] = np.bincount(px, w, PIX)
            Q[k, c] = (w**2).sum()
        u = [surveys.xyz(g[0], g[1], np.ones(g.shape[1])) for g in G]
        d, j = cKDTree(u[1]).query(u[0])
        o = (d < np.radians(1.5 / 3600)) & (np.abs(G[0][2] - G[1][2][j]) < 0.003)
        same += o.sum(), len(o)
        N += (W[0][o] * W[1][j[o]]).sum()
    return M, T, Q, same[0] / same[1], N


def cut(alm):
    a = hp.Alm.getlmax(len(alm))
    return hp.resize_alm(alm.astype('c16'), a, a, TOP, TOP)


def spectra(src, folder, own, reach, real=True):
    """the lensing at the galaxies: (the real map or that of the mock's own matter, Planck or ACT, survey, l). The power of both maps of galaxies on the whole common sky, without the noise of their numbers, and of their product, with that of the galaxies that both have. The same with this
    noise where each map of the lensing can be used, for the errors: (Planck, ACT, Planck with ACT; survey; survey; l). And area, share of common galaxies, its part in the product, galaxies
    """
    M, T, Q, same, N = crowds(src, reach)
    K = [np.ones(PIX)] + [C.sky(m, folder)[1].astype('f8') for m in MAPS]
    U = []
    out = np.zeros((2, len(MAPS), 2, TOP + 1))
    P = lambda a, b: hp.alm2cl(a, b) * (4 * np.pi) ** 2
    for use in K:
        t = T * use
        R = t.sum(1)[None] / (M * use).sum(2)
        U.append(
            [
                hp.map2alm(
                    (M[k] * use * R[k][:, None] - t).sum(0) / t.sum() / hp.nside2pixarea(NS), lmax=TOP, iter=0
                )
                for k in (0, 1)
            ]
        )
        noise = 4 * np.pi * (Q * R**2).sum(1) / t.sum() ** 2 if use is K[0] else noise
    for b, m in enumerate(MAPS):
        for k in (0, 1):
            if real:
                out[0, b, k] = 4 * np.pi * hp.alm2cl(cut(C.sky(m, folder)[0]), U[b + 1][k])
            if own is not None:
                out[1, b, k] = 4 * np.pi * hp.alm2cl(own, U[b + 1][k])
    power = np.array([P(U[0][0], U[0][0]) - noise[0], P(U[0][1], U[0][1]) - noise[1], P(*U[0])])
    cov = np.array(
        [
            [[P(U[a][p], U[b][q]) for q in (0, 1)] for p in (0, 1)]
            for a, b in ((1, 1), (len(MAPS), len(MAPS)), (1, len(MAPS)))
        ]
    )
    return out, power, cov, np.r_[(T > 0).any(0).mean() * 41252.96, same, 4 * np.pi * N / T.sum() ** 2, noise]


def one(job):
    """one of our own mocks, or the red galaxies of one of DESI's mocks, with lost fibres (abacus) or without (whole), weighted as beside BOSS"""
    which, i, folder, work = job
    src = work + '/same_%s%04d' % (which, i)
    shutil.rmtree(src, ignore_errors=True)
    own = which == 'r00'
    mocks.small('r00', i if own else 0, src, folder, {'BOSS'})
    mocks.small(which, i, src, folder, {'LRG'})
    k = (
        cut(C.own(i, folder, 'BOSS2', which=which)['kappa'])
        if not own or os.path.exists(folder + '/skymaps/c000_%03d.npz' % i)
        else None
    )
    q = [spectra(src, folder, k, reach, own) for reach in PARTS.values()]
    shutil.rmtree(src, ignore_errors=True)
    print(which, i, 'done', flush=True)
    return q


def voids(job):
    """the lensing at the voids of both surveys on the common sky: (the real map or that of the mock's own matter, survey, sum and weight)"""
    which, i, folder = job
    both = [
        sum(np.load(folder + '/small/%s_%s.npz' % (k, c))['place'].astype('f8') for c in CAPS) > 0
        for k in PAIR
    ]
    here = hp.ud_grade((both[0] & both[1]).astype('f8'), NS // 2) > 0.5
    z0, z1 = next(iter(PARTS.values()))
    out = np.zeros((2, 2, 2))
    own = which == 'r00' and os.path.exists(folder + '/skymaps/c000_%03d.npz' % i)
    if own:
        k = C.own(i, folder, 'BOSS2')['kappa']
        leave = next(j for j in range(C.MANY) if C.num('BOSS2', j) == i)
    for m in MAPS:
        F = C.Filter(m, folder)
        area = np.flatnonzero(
            hp.ud_grade(here.astype('f4'), C.NS) * hp.ud_grade(F.use.astype('f4'), C.NS) > 0.5
        )[::7]
        for a, side in enumerate(PAIR):
            for n in LISTS[side]:
                for kind in C.KINDS[:2]:
                    v, c, _, z = C.places(which, i, n, kind, folder)
                    o = here[hp.vec2pix(NS // 2, *v.T)] & (z > z0) & (z < z1) & F.use[hp.vec2pix(NS, *v.T)]
                    for j in range(len(C.CUTS['kappa']) - 1):
                        q = v[o & (c == j)]
                        if not len(q) or F.shape(n, kind, j)[1] == 1.0:
                            continue  # too few voids of this class to say what to expect
                        x = F.at(q, n, kind, j)[0]
                        u = 1 / F.maps[n, kind, j, None, None, True][area].var()
                        out[0, a] += u * x.sum(), u * len(q)
                        if own:
                            out[1, a] += u * F.at(q, n, kind, j, alm=k, leave=leave)[0].sum(), u * len(q)
                F.maps = {}
    print('voids', which, i, 'done', flush=True)
    return out


def main(folder, work):
    [C.sky(m, folder) for m in MAPS]
    R = [('r00', 10 * p + v) for v in range(4) for p in range(10)]
    D = [('abacus', p) for p in range(10)] + [('whole', p + 100 * d) for d in (0, 1) for p in range(10)]
    out = {}
    with ProcessPoolExecutor(int(os.environ.get('JOBS', 12)), mp_context=get_context('spawn')) as ex:
        Q = list(ex.map(one, [(w, i, folder, work) for w, i in R + D]))
        V = list(ex.map(voids, [(w, i, folder) for w, i in R]))
    for a, part in enumerate(PARTS):
        y = np.array([q[a][0][1, :, 1] for q in Q[len(R) :]]).reshape(3, 10, len(MAPS), -1)
        out |= {
            part + '|' + k: np.array([q[a][b] for q in Q[: len(R)]])
            for b, k in enumerate(('own', 'power', 'cov', 'info'))
        }
        out[part + '|lost'] = y[0] - (y[1] + y[2]) / 2
    np.savez(folder + '/cross/same_sky_mocks.npz', voids=np.array(V), **out)


# ---------------------------------------------------------------- what comes out


class Ruler:
    """what our mocks expect of both surveys, and how to weigh maps and angular scales. leave: without this simulation, for mocks of our own on the map of their own matter, which lose no fibres and share the grid of the expected values"""

    def __init__(s, q, folder, leave=None):
        k = [a for a in range(len(q['own'])) if a % 10 != leave and q['own'][a, 1].any()]
        P = q['own'][k, 1].mean(0)
        s.more = np.ones((len(MAPS), 1, TOP + 1))
        if leave is None:
            x = q['lost'].mean(0)
            P = P + np.stack([0 * x, x], 1)
            s.more = np.mean(
                [
                    [C.Filter(m, folder).shows.get(n, 1.0) * C.grid(n)[: TOP + 1] for m in MAPS]
                    for n in ('BOSS2', 'LRG1', 'LRG2')
                ],
                0,
            )[
                :, None
            ]  # the real maps show a little more or less than all lensing, and have lost nothing to a grid
        s.P = np.array([[C.smooth(P[b, k]) for k in (0, 1)] for b in range(len(MAPS))]) * s.more
        g = q['cov'].mean(0)
        s.F = np.array(
            [
                s.P[b].mean(0)
                / C.smooth(C.sky(m, folder)[2], 0.05)[: TOP + 1]
                / C.smooth((g[b, 0, 0] + g[b, 1, 1]) / 2, 0.05)
                for b, m in enumerate(MAPS)
            ]
        ) * (2 * l + 1)
        E = np.load(folder + '/cross/parts.npz')['sims'][:, :, 0, :, 1].mean(1).sum(1)
        w = np.array(
            [
                np.mean(
                    [
                        E[C.SAMPLES.index(n)][a : C.LMAX if b > TOP else b].sum()
                        for n in ('BOSS2', 'LRG1', 'LRG2')
                    ]
                )
                for a, b in BANDS
            ]
        )
        s.w = w / w.sum()  # how much each band counts for the voids
        s.H = np.zeros((2, len(MAPS), TOP + 1))
        s.T = np.zeros((2, len(BANDS), len(MAPS), TOP + 1))
        for k in (0, 1):
            for j, (a, b) in enumerate(BANDS):
                s.T[k, j, :, a:b] = s.F[:, a:b] / (s.F * s.P[:, k])[:, a:b].sum()
            s.H[k] = np.tensordot(s.w, s.T[k], 1)

    def bands(s, X):
        return np.einsum('kjbl,bkl->kj', s.T, X)

    def __call__(s, X):
        return np.einsum('kbl,bkl->k', s.H, X)

    def error(s, cov, folder):
        """covariance of both amplitudes, from the power of the maps of the lensing (all matter and their noise) and of the maps of the galaxies"""
        A = [cut(C.sky(m, folder)[0]) for m in MAPS]
        f = [np.load(folder + '/cross/sky_%s.npz' % m)['sky'] for m in MAPS]
        N = range(len(MAPS))
        at = lambda a, b, p, r: cov[a][p, r] if a == b else cov[2][p, r] if a < b else cov[2][r, p]
        K = {(a, b): C.smooth(hp.alm2cl(A[a], A[b]) / (f[a] * f[b]).mean(), 0.05) for a in N for b in N}
        return np.array(
            [
                [
                    sum(
                        (s.H[p, a] * s.H[r, b] * K[a, b] * at(a, b, p, r) / (2 * l + 1)).sum()
                        for a in N
                        for b in N
                    )
                    for r in (0, 1)
                ]
                for p in (0, 1)
            ]
        )


def ten(y):
    """mean and error. The observers in one simulation count as one"""
    z = np.array([np.mean(y[k::10], 0) for k in range(10)])
    return z.mean(0), z.std(0, ddof=1) / 10**0.5


def less(E):
    return (E[0, 0] + E[1, 1] - 2 * E[0, 1]) ** 0.5


def say(tag, a, s, d, e):
    print(
        '%-46s BOSS %.3f ± %.3f, DESI %.3f ± %.3f, BOSS less DESI %+.3f ± %.3f'
        % (tag, a[0], s[0], a[1], s[1], d, e),
        flush=True,
    )


def table(q, part):
    return {k.partition('|')[2]: q[k] for k in q.files if k.startswith(part + '|')}


def readings(V):
    return V[..., 0] / np.maximum(V[..., 1], 1e-30)


def expect(folder):
    """the mocks alone"""
    q = np.load(folder + '/cross/same_sky_mocks.npz')
    for part in PARTS:
        S = table(q, part)
        R = Ruler(S, folder)
        N = np.array([R(x) for x in S['own'][:, 0]])
        lev = N.mean(0)
        E = np.mean([R.error(c, folder) for c in S['cov']], 0)
        d = N[:, 0] - N[:, 1]
        have = [a for a in range(len(S['own'])) if S['own'][a, 1].any()]
        A = []
        print('--- galaxies, %s, %.0f square degrees' % (part, S['info'][:, 0].mean()))
        say('mocks on the real maps: level, scatter', lev, N.std(0, ddof=1), d.mean(), d.std(ddof=1))
        print(
            '%-46s BOSS %.3f, DESI %.3f, BOSS less DESI %.3f, correlation of both %.2f'
            % (
                'the same scatter from the power of the maps',
                *np.diag(E) ** 0.5,
                less(E),
                E[0, 1] / (E[0, 0] * E[1, 1]) ** 0.5,
            )
        )
        for a in have:
            r = Ruler(S, folder, a % 10)
            A.append(
                [
                    r(S['own'][a, 1]),
                    r(S['own'][a, 1] + S['own'][a, 0]) - np.mean([r(x) for x in S['own'][:, 0]], 0),
                ]
            )
        A = np.array(A)
        for j, tag in enumerate(('should be 1, 1 and 0: without noise', 'with the noise of the real maps')):
            (m, s), (dm, ds) = ten(A[:, j]), ten(A[:, j, 0] - A[:, j, 1])
            say(tag, m, s, dm, ds)
        print(
            '%-46s BOSS %.3f, DESI %.3f, BOSS less DESI %.3f'
            % (
                '   one such survey scatters by',
                *A[:, 1].std(0, ddof=1),
                (A[:, 1, 0] - A[:, 1, 1]).std(ddof=1),
            )
        )
        y = np.array([R(np.stack([0 * x, x], 1) * R.more)[1] for x in S['lost']])
        print(
            'lost fibres change the lensing at DESI\'s galaxies by %+.3f ± %.3f. How much the scales count: '
            % (y.mean(), y.std(ddof=1) / len(y) ** 0.5)
            + ', '.join('%d-%d %.2f' % (a, b - (b > TOP), w) for (a, b), w in zip(BANDS, R.w))
        )
    V = q['voids']
    r = readings(V)
    d = r[:, 0, 0] - r[:, 0, 1]
    print('--- voids')
    say(
        'mocks on the real maps: level, scatter',
        r[:, 0].mean(0),
        r[:, 0].std(0, ddof=1),
        d.mean(),
        d.std(ddof=1),
    )
    y = r[V[:, 1, 0, 1] > 0, 1]
    (m, s), (dm, ds) = ten(y), ten(y[:, 0] - y[:, 1])
    say('should be 1, 1 and 0: without noise', m, s, dm, ds)


def measure(folder):
    """the real surveys, once"""
    if os.path.exists(folder + '/cross/same_sky.npz'):
        sys.exit('already read: python same_sky.py show')
    out = {}
    for part, reach in PARTS.items():
        out |= {
            part + '|' + k: x
            for k, x in zip(('own', 'power', 'cov', 'info'), spectra(folder, folder, None, reach))
        }
    np.savez(folder + '/cross/same_sky.npz', voids=voids(('real', 0, folder)), **out)


def bandpower(P):
    return np.array([[((2 * l + 1) * p)[a:b].sum() for a, b in BANDS] for p in P])


def show(folder):
    q, x = np.load(folder + '/cross/same_sky_mocks.npz'), np.load(folder + '/cross/same_sky.npz')
    out = {}
    first = None
    for part in PARTS:
        S, D = table(q, part), table(x, part)
        R = Ruler(S, folder)
        N = np.array([R(y) for y in S['own'][:, 0]])
        y = np.array([R(y[1] * R.more) for y in S['own'] if y[1].any()])
        f = np.array([R(np.stack([0 * y, y], 1) * R.more) for y in S['lost']])
        E = (
            R.error(D['cov'], folder)
            + np.cov(N.T) / len(N)
            + np.cov(np.array([y[k::10].mean(0) for k in range(10)]).T) / 10
            + np.cov(f.T) / len(f)
        )  # chance, the level, and what we expect
        a = R(D['own'][0]) - N.mean(0)
        s = np.diag(E) ** 0.5
        d, e = a[0] - a[1], less(E)
        w = np.linalg.solve(E, [1, 1])
        print(
            '--- %s: %.0f square degrees, DESI has %.2f of BOSS\'s galaxies there, too'
            % (part, *D['info'][:2])
        )
        say('lensing at the galaxies', a, s, d, e)
        print('%46s %+.1f errors | both as one: %.3f ± %.3f' % ('', d / e, w @ a / w.sum(), w.sum() ** -0.5))
        T = np.array([R.bands(y) for y in S['own'][:, 0]])
        B = R.bands(D['own'][0]) - T.mean(0)
        t = T[:, 0] - T[:, 1]
        print(
            '   by scale: '
            + ' | '.join(
                '%d-%d BOSS %.2f ± %.2f, DESI %.2f ± %.2f, difference %+.2f ± %.2f'
                % (
                    u,
                    v - (v > TOP),
                    B[0, j],
                    T[:, 0, j].std(ddof=1),
                    B[1, j],
                    T[:, 1, j].std(ddof=1),
                    B[0, j] - B[1, j],
                    t[:, j].std(ddof=1),
                )
                for j, (u, v) in enumerate(BANDS)
            )
        )
        first = first or (a, N)
        G, M = bandpower(D['power']), np.array([bandpower(p) for p in S['power']])
        m = M.mean(0)
        r = lambda g: g[2] / np.sqrt(g[0] * g[1])
        c = np.array([r(g) for g in M])
        own = D['info'][2] * np.array([(2 * l + 1)[u:v].sum() for u, v in BANDS]) / G[2]
        print(
            '   power of the maps of galaxies over the mocks: '
            + ' | '.join(
                '%d-%d BOSS %.2f ± %.2f, DESI %.2f ± %.2f, BOSS times DESI %.2f ± %.2f'
                % (
                    u,
                    v - (v > TOP),
                    *[z for k in range(3) for z in (G[k, j] / m[k, j], M[:, k, j].std(ddof=1) / m[k, j])],
                )
                for j, (u, v) in enumerate(BANDS)
            )
        )
        print(
            '   correlation of the two maps: '
            + ' | '.join(
                '%d-%d %.3f, mocks %.3f ± %.3f, from the galaxies that both have %.2f'
                % (u, v - (v > TOP), r(G)[j], c[:, j].mean(), c[:, j].std(ddof=1), own[j])
                for j, (u, v) in enumerate(BANDS)
            )
        )
        out |= {
            part: np.array([*a, *s, d, e, w @ a / w.sum(), w.sum() ** -0.5]),
            part + '|bands': B,
            part + '|power': G / m,
            part + '|correlation': np.array([r(G), c.mean(0), c.std(0, ddof=1)]),
            part + '|info': D['info'],
        }
    r = readings(q['voids'])[:, 0]
    y = readings(x['voids'])[0] - r.mean(0)
    d = r[:, 0] - r[:, 1]
    print('--- voids')
    say('lensing at the voids on the same sky', y, r.std(0, ddof=1), y[0] - y[1], d.std(ddof=1))
    print(
        '%46s %+.1f errors | mocks that differ more: %d of %d'
        % ('', (y[0] - y[1]) / d.std(ddof=1), (np.abs(d - d.mean()) > abs(y[0] - y[1])).sum(), len(d))
    )
    z = np.r_[first[0], y]
    C4 = np.cov(np.hstack([first[1], r]).T)
    I = np.linalg.inv(C4) * (len(r) - 6) / (len(r) - 1)
    w = I.sum(0) / I.sum()
    c = (z - w @ z) @ I @ (z - w @ z)
    print(
        'one number for the galaxies and the voids of both: %.3f ± %.3f, chi2 = %.1f for 3 degrees of freedom, chance %.2f'
        % (w @ z, I.sum() ** -0.5, c, chi2.sf(c, 3))
    )
    np.savez(
        folder + '/cross/same_sky_show.npz',
        together=np.array([w @ z, I.sum() ** -0.5, c]),
        voids=np.array([*y, *r.std(0, ddof=1), y[0] - y[1], d.std(ddof=1)]),
        **out,
    )


if __name__ == '__main__':
    job, folder = sys.argv[1], sys.argv[-1]
    if job == 'mocks':
        main(folder, sys.argv[2])
        expect(folder)
    if job == 'expect':
        expect(folder)
    if job == 'real':
        measure(folder)
        show(folder)
    if job == 'show':
        show(folder)
