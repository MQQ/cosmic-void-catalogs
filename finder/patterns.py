"""False patterns on the sky: has something other than the universe drawn on our maps of the galaxies? The images from which the galaxies were chosen were taken in strips, stars and dust hide some of them, and fibres miss others.
Two results made us ask: the voids beyond z = 0.6 look 3.9% +- 1.0% longer from east to west than from north to south (ap_checks.py), and the voids of BOSS bend the light of the CMB too little (cross.py).

Three questions, one after the other. The first two need no voids.
1. Between distances. A false pattern lies in front of all galaxies alike, but galaxies at very different distances have nothing to do with each other. So the maps of two shells at least 100 Mpc/h apart must not agree on
   the sky, not in any direction either.
2. Galaxies around galaxies. Are the pairs of galaxies of one sample, 12 to 96 Mpc/h apart, stretched across the sky as the voids are? Every galaxy pair counts here, not only those around voids.
3. Voids in a map without any pattern on the sky. Every patch of 0.9 degrees is given the number of galaxies that it should have (surveys.flatten), in the real surveys and in the mocks, and the voids are searched again.
   No false pattern survives that, as long as it is the same at all distances in the sample. The real structure along the line of sight does.

Rules, written down on 29 December 2026 before the real surveys were read:
1. A false pattern is there if one of the six means (BOSS and DESI; in all directions, north-south less east-west, one diagonal less the other) lies more than 3 sigma from the mean of the simulated surveys. Chance does that in 1.6% of cases. The scatter
   is that of the fast mocks. (First written with their mean, too. But the first look at the mocks showed that the EZmocks have a pattern of their own in all directions, 3 sigma strong, from their simple way to hand out fibres. The simulated surveys
   copy DESI's real way. Changed before the real surveys were read.)
2. The galaxies themselves are stretched across the sky if the mean of the eight samples, for one of the two pairs of directions, is more than 3 sigma from zero.
3. For the three samples beyond z = 0.6 together, north-south against east-west (-0.039 so far): patterns on the sky are the cause if the voids of the flat maps bring the number at least halfway to zero, and by more than twice
   what the same step does to the mocks at random. They are ruled out as the cause if such a move of half the way is excluded at 2 sigma. Anything else stays open.
Whatever comes out, the results so far are reported next to the new ones. If 1 or 3 finds false patterns, the final results of the paper come from flat maps for all samples, real and simulated. If not, they stay as they are.

What came out (29 December 2026, output/patterns.txt):
1. BOSS has a false pattern: north-south less east-west lies 3.1 sigma from the simulated surveys, and none of 500 mocks has as much in the eight distances. The other five means are within 2.1 sigma. So the final results come from flat maps. Looked at
   afterwards: along the camera's scan lines the excess is as strong (2.8 sigma; 0.4% of the mocks have more), so the images are a likely cause, but this doesn't prove it.
2. The galaxies are not clearly stretched: -0.012 +- 0.006 for all eight samples (2.0 sigma), -0.020 +- 0.008 beyond z = 0.6.
3. Patterns that are the same at all distances of a sample are ruled out as the cause of the voids' stretch. Beyond z = 0.6 it goes from -0.039 to -0.036 +- 0.010 in the flat maps, and half the way to zero is excluded at 2.9 sigma.
   What is left: chance, or a fault that changes with the distance.

    python patterns.py web /data                       once: which places on the sky lie within 4 degrees of each other   -> /data/patterns/web_*.npy
    python patterns.py count ez 17 <work> /data        both counts for one survey (sets and numbers as in job.py)         -> /data/patterns/ez/0017.npz
    python patterns.py pole abacus 3 <work> /data      the second count in a map stretched by 5% along the axis of the sky -> /data/patterns/abacus-pole/0003.npz
    python patterns.py expect /data                    what the simulated surveys say: the errors, and what a stretch would do
    python patterns.py real /data                      the real surveys
    FLAT=64 python job.py ez 17 <work> /data novide    the voids of one survey in a flat map                              -> /data/flat64/mocks/ez/0017 (real: /data/flat64/catalogs)
    FLAT=64 python ap_checks.py sky ez 17 <work> /data and the galaxies around them, by the angle to five directions      -> /data/flat64/sky/ez/0017.npz
    python patterns.py flat /data [real]               the third question
    python patterns.py web scan /data; python patterns.py lines patchy 17 <work> /data; python patterns.py scan real /data       after the first answer: does BOSS's pattern follow the lines in which the camera of SDSS took the images?
"""

import os
import sys
import glob
import time
import shutil
import numpy as np
import numba as nb
import healpy as hp

os.environ.setdefault(
    'RULER', 'c000'
)  # the simulated surveys that these rules were written for: those that said what to expect until 28 December 2026
import surveys
import voids
import mocks
import job
import growth
import ap_checks as checks
from stats import DR, NMU
from surveys import CAPS

NS = 256
NPIX = 12 * NS**2
THETA = np.array([0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.5, 3.0, 4.0])
NT, NF = (
    len(THETA) - 1,
    8,
)  # degrees between two places, and eight directions of 22.5 degrees each: 0 is north, 4 is east
SHELLS = {
    'BOSS': (0.2, 0.3, 0.4, 0.5, 0.6, 0.75),
    'BGS': (0.1, 0.2, 0.3, 0.4),
    'LRG': (0.4, 0.5, 0.6, 0.7, 0.8, 0.95, 1.1),
    'ELG': (0.8, 0.95, 1.1, 1.2),
}
FAMILY = {'BOSS': ('BOSS',), 'DESI': ('BGS', 'LRG', 'ELG')}
APART = 100.0
NR = checks.NR
EPS = checks.EPS
MOST = 150000  # galaxies in the middle of the pairs, at most

# ---------------------------------------------------------------- between distances


@nb.njit(cache=True, parallel=True)
def _web(v, z, zlow, cmin, edges, fill, st, q, b):
    """for every place the later ones within reach, and their class of distance and direction. fill False: only how many"""
    n = len(v)
    c = np.zeros(n, np.int64)
    ne = len(edges) - 1
    for p in nb.prange(n):
        k = st[p] if fill else 0
        m = 0
        for j in range(p + 1, n):
            if z[j] < zlow[p]:
                break
            s = v[p, 0] * v[j, 0] + v[p, 1] * v[j, 1] + v[p, 2] * v[j, 2]
            if s < cmin:
                continue
            t = np.degrees(np.arccos(min(s, 1.0)))
            if t < edges[0] or t >= edges[ne]:
                continue
            if fill:
                i = 0
                while t >= edges[i + 1]:
                    i += 1
                m0 = v[p, 0] + v[j, 0]
                m1 = v[p, 1] + v[j, 1]
                m2 = v[p, 2] + v[j, 2]
                r = np.sqrt(m0 * m0 + m1 * m1 + m2 * m2)
                m0 /= r
                m1 /= r
                m2 /= r
                h = max(np.sqrt(m0 * m0 + m1 * m1), 1e-9)
                d0 = v[j, 0] - v[p, 0]
                d1 = v[j, 1] - v[p, 1]
                d2 = v[j, 2] - v[p, 2]
                e = (-m1 * d0 + m0 * d1) / h
                f = (-m2 * m0 * d0 - m2 * m1 * d1) / h + h * d2
                a = (np.degrees(np.arctan2(e, f)) + 90.0 / NF) % 180.0
                q[k + m] = j
                b[k + m] = i * NF + min(int(a / (180.0 / NF)), NF - 1)
            m += 1
        c[p] = m
    return c


SCAN = (
    95.0,
    0.0,
)  # right ascension and declination of one pole of the great circles along which the camera of SDSS took its images


def web(folder, scan=False):
    """the places that any of the surveys has seen. scan: directions count from the lines of the camera instead of from north"""
    seen = np.zeros(NPIX, bool)
    for k in SHELLS:
        for c in CAPS:
            seen |= hp.ud_grade(np.load(folder + '/small/%s_%s.npz' % (k, c))['place'].astype('f8'), NS) > 0
    at = np.flatnonzero(seen)
    v = np.stack(hp.pix2vec(NS, at), 1)
    if scan:
        w = hp.ang2vec(*SCAN, lonlat=True)
        e = np.cross([0, 0, 1.0], w)
        v = v @ np.stack([e, np.cross(w, e), w], 1)
        o = np.argsort(-v[:, 2])
        at, v = at[o], v[o]  # that pole on top
    z = v[:, 2]
    far = np.radians(THETA[-1])
    low = np.sin(np.maximum(np.arcsin(z) - far, -np.pi / 2))
    no = np.empty(0, np.int64)
    c = _web(v, z, low, np.cos(far), THETA, False, no, np.empty(0, np.int32), np.empty(0, np.uint8))
    st = np.r_[0, np.cumsum(c)]
    q, b = np.empty(st[-1], np.int32), np.empty(st[-1], np.uint8)
    _web(v, z, low, np.cos(far), THETA, True, st, q, b)
    os.makedirs(folder + '/patterns', exist_ok=True)
    print(len(at), 'places,', st[-1], 'pairs')
    for n, x in dict(at=at, st=st, q=q, b=b).items():
        np.save(folder + '/patterns/web%s_%s.npy' % ('-scan' * scan, n), x)


def shells(kind, src, at):
    """for each cap: galaxies less the number expected, and the number expected, in every shell (columns) and at every place (rows)"""
    out = []
    for cap in CAPS:
        s = np.load(src + '/small/%s_%s.npz' % (kind, cap))
        g = s['g'].astype('f8')
        px = hp.ang2pix(NS, g[0], g[1], lonlat=True)
        place, region = s['place'].astype('f8'), s['region']
        D, E = [], []
        for a, b in zip(SHELLS[kind][:-1], SHELLS[kind][1:]):
            k = (g[2] >= a) & (g[2] < b)
            d = np.bincount(px[k], g[3][k], NPIX)
            e = hp.ud_grade(place * (s['dens'] * surveys.shells((a, b))).sum(1)[region], NS, power=-2)
            e *= d.sum() / e.sum()
            d[e <= 0] = 0
            D.append(d[at] - e[at])
            E.append(e[at])
        out.append((np.stack(D, 1), np.stack(E, 1)))
    return out


@nb.njit(cache=True, parallel=True)
def _sums(F, E, st, q, b, nbin, nt):
    n, S = F.shape
    W = np.zeros((nt, nbin, S, S))
    V = np.zeros((nt, nbin, S, S))
    for t in nb.prange(nt):
        a = np.zeros((nbin, S))
        c = np.zeros((nbin, S))
        for p in range(t, n, nt):
            if E[p].max() <= 0:
                continue
            a[:] = 0
            c[:] = 0
            for k in range(st[p], st[p + 1]):
                j = q[k]
                u = b[k]
                for s in range(S):
                    a[u, s] += F[j, s]
                    c[u, s] += E[j, s]
            for u in range(nbin):
                for i in range(S):
                    f = F[p, i]
                    e = E[p, i]
                    if e > 0:
                        for s in range(S):
                            W[t, u, i, s] += f * a[u, s]
                            V[t, u, i, s] += e * c[u, s]
    return W, V


def between(family, src, folder, scan=False):
    """for each cap: the product of two shells' maps, and of the numbers expected, by distance and direction on the sky and by shell"""
    at, st, q, b = (
        np.load(folder + '/patterns/web%s_%s.npy' % ('-scan' * scan, n), mmap_mode='r')
        for n in ('at', 'st', 'q', 'b')
    )
    at, st = np.array(at), np.array(st)
    M = [shells(k, src, at) for k in FAMILY[family]]
    out = []
    for c in range(2):
        W, V = (
            x.sum(0)
            for x in _sums(
                np.concatenate([m[c][0] for m in M], 1),
                np.concatenate([m[c][1] for m in M], 1),
                st,
                q,
                b,
                NT * NF,
                voids.NT,
            )
        )
        out.append((W + W.swapaxes(1, 2), V + V.swapaxes(1, 2)))
    return out


def lines(which, i, work, folder):
    """after the first answer, to find out where BOSS's pattern comes from: the same count, with directions along and across the lines in which the camera of SDSS took the images"""
    f = folder + '/patterns/scan/%s/%04d.npz' % (which, i)
    src = folder
    if os.path.exists(f):
        return
    if which != 'real':
        src = work + '/s_%s%04d' % (which, i)
        shutil.rmtree(src, ignore_errors=True)
        mocks.small(which, i, src, folder, {'BOSS'})
    out = {
        'BOSS_%s_%s' % (c, k): x
        for c, q in zip(CAPS, between('BOSS', src, folder, True))
        for k, x in zip('WV', q)
    }
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f + '.tmp.npz', **out)
    os.rename(f + '.tmp.npz', f)
    if src != folder:
        shutil.rmtree(src, ignore_errors=True)


def far(family):
    """which pairs of shells are far apart"""
    e = np.array(
        [
            surveys.dist(np.array([a, b]))
            for k in FAMILY[family]
            for a, b in zip(SHELLS[k][:-1], SHELLS[k][1:])
        ]
    )
    return np.array(
        [[max(e[j, 0] - e[i, 1], e[i, 0] - e[j, 1]) >= APART for j in range(len(e))] for i in range(len(e))]
    )


# ---------------------------------------------------------------- galaxies around galaxies


def close(p, seed, eps=0.0):
    """the galaxies and the expected galaxies around the galaxies of one sample, by the angle to five directions (ap_checks.directions). eps: in a map stretched by so much along the axis of the sky"""
    d = np.sqrt((p.g**2).sum(1))
    k = np.flatnonzero((d >= p.d0) & (d < p.d1))
    rng = np.random.default_rng([seed, len(p.name), ord(p.cap[0])])
    if len(k) > MOST:
        k = rng.choice(k, MOST, replace=False, p=p.wg[k] / p.wg[k].sum())
    f = np.array([1, 1, 1 + eps])
    c = p.g[k] * f
    u = checks.directions(c)
    out = dict(n=len(k), north=(u[:, 1, 2] ** 2).sum())
    for name, x, w in (('D', p.g * f, p.wg), ('R', p.r * f, p.wr * p.wg.sum() / p.wr.sum())):
        lo = np.minimum(x.min(0), c.min(0)) - 1.0
        cs = 24.0
        m = np.ceil((np.maximum(x.max(0), c.max(0)) + 1 - lo) / cs).astype(int)
        st, o = voids._cells(x, lo, cs, *m)
        out[name] = checks._around(c, u, x[o], np.asarray(w)[o], st, lo, cs, *m, DR, NR, NMU, voids.NT).sum(0)
    return out


def count(which, i, work, folder, pole=False):
    f = folder + '/patterns/%s%s/%04d.npz' % (which, '-pole' * pole, i)
    t0 = time.time()
    if os.path.exists(f):
        return
    names = [n for n in job.samples(which) if n in os.environ.get('ONLY', n).split(',')]
    kinds = {k for n in names for k in surveys.SLICES[n][0]}
    src = folder
    out = {}
    if which != 'real':
        src = work + '/p_%s%04d' % (which, i)
        shutil.rmtree(src, ignore_errors=True)
        mocks.small(which, i, src, folder, kinds)
    if not pole:
        for y, K in FAMILY.items():
            if set(K) <= kinds:
                for c, (W, V) in zip(CAPS, between(y, src, folder)):
                    out['%s_%s_W' % (y, c)] = W
                    out['%s_%s_V' % (y, c)] = V
                print('%s %d %5.0f s %s between distances' % (which, i, time.time() - t0, y), flush=True)
    for n in names:
        for c in CAPS:
            if n == 'SDSS' and c == 'SGC':
                continue
            with checks.big(n, c):
                p = surveys.load(n, c, src, step=0.5)
                q = close(p, i, EPS * pole)
                del p
            out.update({'%s_%s_%s' % (n, c, k): v for k, v in q.items()})
            print('%s %d %5.0f s %s %s' % (which, i, time.time() - t0, n, c), flush=True)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(
        f + '.tmp.npz',
        **{k: np.asarray(v, 'f4') if np.ndim(v) == 3 and k[-1] in 'DR' else v for k, v in out.items()},
    )
    os.rename(f + '.tmp.npz', f)
    if src != folder:
        shutil.rmtree(src, ignore_errors=True)


# ---------------------------------------------------------------- what comes out


def load(folder, w):
    return {
        int(os.path.basename(f)[:4]): dict(np.load(f))
        for f in sorted(glob.glob(folder + '/patterns/%s/*.npz' % w))
        if '.tmp' not in f
    }


def fast(n):
    return 'patchy' if n.startswith('BOSS') else 'abacus' if n in ('SDSS', 'BGS20') else 'ez'


def chance(x2, n):
    from scipy.stats import chi2

    return chi2.sf(x2, n)


PARTS = ('in all directions', 'north-south less east-west', 'one diagonal less the other')


def agree(q, family):
    """how much the maps of shells far apart agree on the sky, both caps together: 3 parts x the distances THETA"""
    use = far(family)
    W, V = (sum(q['%s_%s_%s' % (family, c, k)] for c in CAPS) for k in 'WV')
    w = ((W * use).sum((1, 2)) / (V * use).sum((1, 2))).reshape(NT, NF)
    a = 2 * np.pi * np.arange(NF) / NF
    return np.array([w.mean(1), 2 * (w * np.cos(a)).mean(1), 2 * (w * np.sin(a)).mean(1)])


def distances(folder, real, sub=''):
    """the first question. Each number: the real survey less the mean of the simulated surveys. One number for each part: the mean over the distances, weighted by the scatter. sub: 'scan/' for BOSS along the lines of the camera (lines)"""
    x = load(folder, sub + 'real') if real else None
    out = []
    for y in ('BOSS',) if sub else FAMILY:
        F = np.array([agree(q, y) for q in load(folder, sub + ('patchy' if y == 'BOSS' else 'ez')).values()])
        G = np.array(
            [agree(q, y) for q in load(folder, sub + ('c000' if y == 'BOSS' else 'abacus')).values()]
        )
        m, s = G.mean(0), F.std(0, ddof=1)
        W = s**-2.0 / (s**-2.0).sum(1, keepdims=True)
        one = lambda z: ((z - m) * W).sum(-1)
        g = one(G).std(0, ddof=1) / len(G) ** 0.5
        e = np.hypot(one(F).std(0, ddof=1), g)
        X = agree(x[0], y) if real else None
        print(
            '--- %s: %d pairs of shells at least %.0f Mpc/h apart, %d fast mocks. All numbers x 10^4, at %s degrees'
            % (
                y,
                far(y).sum() // 2,
                APART,
                len(F),
                ' '.join('%.1f-%.1f' % (a, b) for a, b in zip(THETA[:-1], THETA[1:])),
            )
        )
        for k, name in enumerate(
            ('in all directions', 'along less across the scans', 'the diagonals between these')
            if sub
            else PARTS
        ):
            C = np.linalg.inv(np.cov(F[:, k].T))
            far_ = lambda z, m: (z - m) @ C @ (z - m)
            o = np.array([far_(z, F[:, k].mean(0)) for z in F[:, k]])
            print(
                '%-28s simulations %s | scatter %s | the mean over the distances ± %.2f, the fast mocks %+.2f ± %.2f'
                % (
                    name,
                    ' '.join('%+.1f' % (1e4 * v) for v in m[k]),
                    ' '.join('%.1f' % (1e4 * v) for v in s[k]),
                    1e4 * e[k],
                    1e4 * one(F)[:, k].mean(),
                    1e4 * one(F)[:, k].std(ddof=1) / len(F) ** 0.5,
                )
                + (
                    (
                        ' | REAL %s | mean %+.2f, %+.1f sigma | chi2 %.1f for %d, %.3f of the mocks have more'
                        % (
                            ' '.join('%+.1f' % (1e4 * v) for v in (X - m)[k]),
                            1e4 * one(X)[k],
                            one(X)[k] / e[k],
                            far_(X[k], m[k]),
                            NT,
                            (o >= far_(X[k], m[k])).mean(),
                        )
                    )
                    if real
                    else ''
                ),
                flush=True,
            )
            if real:
                out.append(one(X)[k] / e[k])
    if real:
        print('the largest of the %d means: %.1f sigma' % (len(out), np.abs(out).max()))


def lean(q, n, pair):
    """7 numbers for one survey: the squash of the galaxy pairs about one direction less that about the other, at 12 to 96 Mpc/h. And what the stretch along the axis of the sky means for north against east"""
    _, a, b = checks.PAIRS[pair]
    D, R = (
        sum(q['%s_%s_%s' % (n, c, k)].astype('f8') for c in CAPS if '%s_%s_D' % (n, c) in q) for k in 'DR'
    )
    D[:, 0] = R[:, 0] = 0
    m = growth.moments(D, R, [(j, j + 1) for j in range(5)], 4, 8)[:, 1]
    g = lambda k: sum(q['%s_%s_%s' % (n, c, k)] for c in CAPS if '%s_%s_D' % (n, c) in q)
    return (m[a] - m[b])[1:], EPS * g('north') / g('n')


class Lean:
    """the reading of one sample's galaxy pairs: how much longer they are from north to south than from east to west (or along one diagonal than along the other)"""

    def __init__(s, n, held, mix=0.3):
        s.n = n
        w = growth.ruler(n)
        s.G = [{i: lean(q, n, p)[0] for i, q in held[w].items()} for p in (0, 1)]
        P = held[w + '-pole']
        s.T = np.mean([(lean(P[i], n, 0)[0] - s.G[0][i]) / lean(P[i], n, 0)[1] for i in P if i in s.G[0]], 0)
        s.F = [{i: lean(q, n, p)[0] for i, q in held[fast(n)].items()} for p in (0, 1)]
        M = np.concatenate([(lambda x: x - x.mean(0))(np.array(list(f.values()))) for f in s.F])
        s.I = growth.inverse(M, mix)
        s.W = s.I @ s.T / (s.T @ s.I @ s.T)
        s.ref = [np.mean(list(g.values()), 0) for g in s.G]
        few = [
            np.std(
                [
                    np.mean([g[i] @ s.W for i in g if growth.kin(w, i, j)])
                    for j in ({10 * (i // 10) for i in g} if w == 'c000' else g)
                ],
                ddof=1,
            )
            / (6 if w == 'c000' else len(g)) ** 0.5
            for g in s.G
        ]
        s.err = [((M @ s.W).std(ddof=1) ** 2 + f**2) ** 0.5 for f in few]

    def __call__(s, x, p):
        return (x - s.ref[p]) @ s.W


def cov(names, err, R):
    """of several samples' readings, with the correlation of those that share space, from the simulated surveys that hold both"""
    import cosmology

    C = np.diag(np.asarray(err) ** 2)
    for a, m in enumerate(names):
        for b, n in enumerate(names[:a]):
            if {(m, n), (n, m)} & cosmology.SHARED:
                w = 'c000' if m in job.SETS['c000'] and n in job.SETS['c000'] else 'abacus'
                i = sorted(set(R[w][m]) & set(R[w][n]))
                if len(i) > 5:
                    r = max(np.corrcoef([R[w][m][j] for j in i], [R[w][n][j] for j in i])[0, 1], 0)
                    C[a, b] = C[b, a] = min(r, 0.9) * err[a] * err[b]
    return C


def average(y, C):
    W = np.linalg.solve(C, np.ones(len(y)))
    W = W / W.sum()
    return W @ y, (W @ C @ W) ** 0.5


GROUPS = (
    ('all', growth.SAMPLES),
    ('beyond z = 0.6', ('BOSS2', 'LRG2', 'LRG+ELG')),
    ('nearer', ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'LRG1')),
)


def voids_too(folder, n, p, weights=False):
    """the same reading for the voids that we have (ap_checks.py): of the fast mocks, by number, and of the real survey. weights: only how the 18 numbers are read"""
    from types import SimpleNamespace

    b, w, f = growth.base(n), growth.ruler(n), fast(n)
    rd = lambda v, pole='': {
        int(os.path.basename(x)[:4]): dict(np.load(x))
        for x in sorted(glob.glob(folder + '/sky/%s%s/*%s.npz' % (v, pole, '_' + n if pole else '')))
        if '.tmp' not in x
    }
    held = {v: rd(v) for v in {b, w, f}}
    P = rd(b, '-pole')
    N = {v: [{i: checks.across(q, n, k)[0] for i, q in held[v].items()} for k in (0, 1)] for v in held}
    T = {
        i: (checks.across(q, n, 0)[0] - N[b][0][i]) / checks.across(q, n, 0)[1]
        for i, q in P.items()
        if i in N[b][0]
    }
    F = [x for k in (0, 1) for x in N[f][k].values()]
    old, growth.vector = growth.vector, lambda x, q: x
    S = SimpleNamespace(
        pars=(('t', '', '-pole', 0.01),),
        teacher=b,
        B=N[b][p],
        S={'': N[b][p], '-pole': {i: N[b][p][i] + 0.01 * T[i] for i in T}},
        F=F,
        N=N[w][p] if w == 'c000' else {},
        C=[],
        H={},
        W={},
    )
    r = growth.Reader(S, dict(pars=(0,), limit=None))
    growth.vector = old
    if weights:
        return (r.A @ r.T @ r.I)[0], r.error(r.scatter())[0]
    return {i: r(x)[0, 0] for i, x in N[f][p].items()}, r(
        checks.across(dict(np.load(folder + '/sky/real/0000.npz')), n, p)[0]
    )[0, 0]


def around(folder, real):
    """the second question. Positive: longer from north to south"""
    held = {w: load(folder, w) for w in ('abacus', 'c000', 'abacus-pole', 'c000-pole', 'ez', 'patchy')}
    x = load(folder, 'real')[0] if real else None
    names = growth.SAMPLES
    L = {n: Lean(n, held) for n in names}
    R = [
        {
            w: {
                n: {i: (lean(q, n, p)[0] @ L[n].W) for i, q in held[w].items() if '%s_NGC_D' % n in q}
                for n in names
            }
            for w in ('abacus', 'c000')
        }
        for p in (0, 1)
    ]
    for p, (name, _, _) in enumerate(checks.PAIRS):
        y, v, u = {}, {}, {}
        for n in names:
            l = L[n]
            V, rv = voids_too(folder, n, p) if real else ({}, 0)
            y[n] = l(lean(x, n, p)[0], p) if real else 0.0
            g = np.array([l(z, p) for z in l.G[p].values()]) + l.ref[p] @ l.W
            t = '%-8s %-31s galaxy pairs ± %.4f, the simulated surveys themselves %+.4f' % (
                n,
                name,
                l.err[p],
                g.mean(),
            )
            if real:
                i = sorted(set(V) & set(l.F[p]))
                a, b = np.array([V[j] for j in i]), np.array([l(l.F[p][j], p) for j in i])
                a, b = a - a.mean(), b - b.mean()
                r = np.corrcoef(a, b)[0, 1]
                k = (a * b).sum() / (b * b).sum()
                v[n] = rv
                u[n] = (rv - k * y[n], a.std(ddof=1), (a - k * b).std(ddof=1))
                o = np.array(list(l.F[p].values()))
                d = lean(x, n, p)[0] - l.ref[p] - y[n] * l.T
                t += ' | REAL %+.4f (%+.1f sigma), what is left: chi2 %.1f for 6' % (
                    y[n],
                    y[n] / l.err[p],
                    d @ l.I @ d,
                ) + ' | voids %+.4f. In the mocks both go together (correlation %+.2f), so of the voids\' %+.4f remains ± %.4f' % (
                    rv,
                    r,
                    u[n][0],
                    u[n][2],
                )
            print(t, flush=True)
        for tag, use in GROUPS:
            C = cov(use, [L[n].err[p] for n in use], R[p])
            m, s = average(np.array([y[n] for n in use]), C)
            t = '%-15s %-31s galaxy pairs %s± %.4f' % (tag, name, '%+.4f ' % m if real else '', s)
            if real:
                t += ' (%+.1f sigma), chi2 against zero %.1f for %d' % (
                    m / s,
                    (lambda z: z @ np.linalg.solve(C, z))(np.array([y[n] for n in use])),
                    len(use),
                )
            print(t, flush=True)


def flat(folder, real, there='/flat64'):
    """the third question"""
    names = growth.SAMPLES
    rd = lambda d, w: {
        int(os.path.basename(x)[:4]): dict(np.load(x))
        for x in sorted(glob.glob(d + '/sky/%s/*.npz' % w))
        if '.tmp' not in x
    }
    F = {w: rd(folder + there, w) for w in ('abacus', 'c000', 'ez', 'patchy')}
    N = {w: {i: q for i, q in rd(folder, w).items() if i in F[w]} for w in F}
    if real:
        X = [dict(np.load(d + '/sky/real/0000.npz')) for d in (folder, folder + there)]
    for p, (name, _, _) in enumerate(checks.PAIRS):
        S = {}
        for n in names:
            W, e = voids_too(folder, n, p, True)
            w, f = growth.ruler(n), fast(n)
            one = lambda q: checks.across(q, n, p)[0] @ W
            g0, g1 = (np.array([one(q) for q in H[w].values()]) for H in (N, F))
            i = sorted(set(N[f]) & set(F[f]))
            m0, m1 = (np.array([one(H[f][j]) for j in i]) for H in (N, F))
            y0, y1 = (one(X[0]) - g0.mean(), one(X[1]) - g1.mean()) if real else (0.0, 0.0)
            S[n] = (y0, y1, e, i, m0 - m0.mean(), m1 - m1.mean(), (g1 - g0).std(ddof=1) / len(g0) ** 0.5)
            print(
                '%-8s %-31s ± %.4f, in the flat map ± %.4f, a step of ± %.4f between them (%d mocks); the simulated surveys %+.4f, flat %+.4f'
                % (n, name, e, m1.std(ddof=1), (m1 - m0).std(ddof=1), len(i), g0.mean(), g1.mean())
                + (' | REAL %+.4f, flat %+.4f, a step of %+.4f' % (y0, y1, y1 - y0) if real else ''),
                flush=True,
            )
        for tag, use in GROUPS:
            e = np.array([S[n][2] for n in use])
            W = e**-2.0 / (e**-2.0).sum()
            y0, y1 = (sum(w * S[n][k] for w, n in zip(W, use)) for k in (0, 1))
            step = sum(w**2 * ((S[n][5] - S[n][4]).var(ddof=1) + S[n][6] ** 2) for w, n in zip(W, use)) ** 0.5
            after = sum(w**2 * S[n][5].var(ddof=1) for w, n in zip(W, use)) ** 0.5
            print(
                '%-15s %-31s in the flat map ± %.4f, the step ± %.4f' % (tag, name, after, step)
                + (
                    ' | REAL %+.4f, flat %+.4f, a step of %+.4f (%+.1f sigma). Half the way to zero would be %+.4f'
                    % (y0, y1, y1 - y0, (y1 - y0) / step, -y0 / 2)
                    if real
                    else ''
                ),
                flush=True,
            )


if __name__ == '__main__':
    what, a, folder = sys.argv[1], sys.argv[2:], sys.argv[-1]
    if what == 'flat':
        flat(sys.argv[2], 'real' in sys.argv)
    if what in ('expect', 'real'):
        distances(folder, what == 'real')
        print()
        around(folder, what == 'real')
    if what == 'web':
        web(folder, 'scan' in a)
    if what == 'lines':
        lines(a[0], int(a[1]), a[2], folder)
    if what == 'scan':
        distances(folder, 'real' in a, 'scan/')
    if what in ('count', 'pole'):
        count(a[0], int(a[1]), a[2], folder, what == 'pole')
