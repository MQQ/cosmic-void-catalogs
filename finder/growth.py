"""Growth and geometry from the galaxies around voids. Galaxies stream out of voids, which squashes the stack of all voids along the line of sight, and so does a wrong map of the universe.

Two things are read: the stack of galaxies around all voids (its mean and its squash at each distance), and the mean shape of the single voids: how fast the density rises from the centre along the line of sight, against the
mean of all directions. The stack alone confuses a stretch along the line of sight with one in all directions. The shapes don't feel the second one.

    python growth.py forecast /data      the errors for each sample, from the mocks alone, for several ways to do it
    python growth.py test /data          hidden universes: simulations with other motions or another geometry, each measured with what the other simulations have taught
    python growth.py real /data          the real surveys. Only after the tests have passed            (ONLY=BGS,LRG1 in the environment: only these samples. CAP=NGC or SGC: only this side of the Milky Way -> real_NGC.npz)

How the stack answers comes from simulations: the same mocks with the galaxies' motions 20% slower and faster, with the map stretched by 5% along the line of sight, and so on (mocks.VARIANTS), all searched again with the
same finder. So nothing is assumed about the voids themselves. The map is stretched, not the mock: the galaxies keep their redshifts, and the finder looks at another map of them (ap_checks.py). At first the galaxies were moved
instead (ANSWERS=moved in the environment). But then the ends of a sample and its falling density move too, which no wrong map of a real survey does, and BOSS2 gave 2.7 times the stretch that was there. The numbers per sample:
    b    the motions, in units of the simulation's: growth rate over galaxy bias, beta. f sigma8 follows with the clustering of the galaxies
    e    the stretch: F_AP = D_M / D_H is 1 + e times that of the assumed cosmology (flat, matter density 0.3152)
    w    how much weaker the galaxies cluster than in the simulation (free, and not used)
    a    a stretch across the line of sight, on top of the stretch e (free, and not used: it also depends on the galaxies' power spectrum)
    h    more random motion of the galaxies, 1 for 200 km/s more, 4 for twice that. Free, but kept within 0.5 of the simulation's (LIMIT); known or without a limit in two of the CHOICES
The answers are noisy, because only 25 simulations give them, and the weights must not take their noise for an answer (Reader). They also bend: a map stretched by 5% changes a little more or less than five times what 1% does.
For universes near the assumed one that is far below the error.
The reference must cluster like the real galaxies. It is the mean of our own surveys (recipes.py, set r00): galaxies placed in the halos of the AbacusSummit simulations so that they cluster like the real ones, seen with the sky and the density of
the real survey. DESI's fibres can't reach every galaxy, and that changes the voids a little. Our surveys don't have this, so it is measured with DESI's own mocks, with and without it ('abacus' less 'whole'), and added. And a tenth of BOSS's
northern sky, observed first, has its own density with redshift. Our surveys don't have this either, so the same surveys are made with it, too ('r00-early', early.py), and the difference is added (lack; EARLY=no in the environment leaves this out, as until
version 1.1 of the catalogs). The answers to a change come from the same surveys. 14 other recipes (r01 to r14) say how much the numbers depend on how the galaxies sit in their halos. This is a part of the error, and it is in the weights, so that numbers which depend on it count less. The scatter
is that of the fast mocks (SDSS and BGS20 have none: there it is that of DESI's AbacusSummit mocks).

Until 28 December 2026 (RULER=c000 in the environment) the reference was the mean of DESI's AbacusSummit mocks, but for BOSS and BGS20 24 surveys of our own (universes.py), and the recipes were not in the errors. The first results of all
(RULER=old ANSWERS=moved) used DESI's mocks for BGS20, whose galaxies cluster 12% less (in power) than the real ones, and for BOSS the stand-in 'thin', which clusters 8% less and has 40% of BOSS's sky. Voids near an edge have other shapes, so the
difference that the smaller sky makes was measured with BOSS's own mocks on both skies, and added. (ANSWERS=maps: the answers for BGS20 and BOSS from DESI's mocks and from 'thin'.)
"""

import os
import sys
import numpy as np
import surveys
from astropy.table import Table
from concurrent.futures import ProcessPoolExecutor
from mocks import VARIANTS

SAMPLES = ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'BOSS2', 'LRG1', 'LRG2', 'LRG+ELG')
KINDS = ('large', 'small')
CAPS = tuple(os.environ.get('CAP', 'NGC,SGC').split(','))
PARS = (
    ('b', '-slow', '-fast', 0.4),
    ('e', '+flat', '+tall', 0.1),
    ('w', '', '-weak', 0.1),
    ('a', '+near', '+wide', 0.06),
    ('h', '', '-hot', 1.0),
)
LIMIT = (
    0.5  # what changes, and by how much between the two sets of mocks. How far h may lie from 0 (one sigma)
)
MAPS = dict(
    flat='map-flat', tall='map-tall', near='map-near', wide='map-wide', low='om0.27', high='om0.37'
)  # '+tall': the same mock in a stretched map (ap_checks.py). '-tall': its galaxies moved (mocks.VARIANTS)
ANSWERS = os.environ.get(
    'ANSWERS', 'own'
)  # own: from the surveys that say what to expect. maps: from DESI's mocks and 'thin' for all samples. moved: these with moved galaxies, as at first
MAIN = dict(
    kinds=KINDS, groups=((0, 9),), step=4, far=8, ell=(0, 1), shapes=True, pars=(0, 1, 2, 3, 4), limit=LIMIT
)  # one class of size, bins of 12 Mpc/h out to 96
CHOICES = {
    'main': {},
    'motions known': dict(pars=(0, 1, 2, 3)),
    'motions free': dict(limit=None),
    'no shapes': dict(shapes=False),
    'shapes, squash': dict(ell=(1,)),
    'large': dict(kinds=('large',)),
    'small': dict(kinds=('small',)),
    'two sizes': dict(groups=((0, 3), (3, 9))),
    'finer': dict(step=2, far=16),
    'to 72': dict(far=6),
    'to 120': dict(far=10),
    'scale known': dict(pars=(0, 1, 2, 4)),
}


def stack(folder, n, k):
    """galaxies and expected galaxies around the voids of one list, both caps: arrays (class, distance, angle)"""
    D = R = V = 0
    for c in CAPS:
        f = folder + '/%s_%s_%s.npz' % (n, c, k)
        if os.path.exists(f):
            q = np.load(f)
            D = D + q['D'].astype('f8')
            R = R + q['R'].astype('f8')
            V = V + q['voids']
    return D, R, V


def moments(D, R, groups, step, far):
    """monopole and quadrupole of galaxies / expected - 1 for each group of sizes: array (group, 2, distance)"""
    out = []
    m = (np.arange(D.shape[2]) + 0.5) / D.shape[2]
    L = np.stack([np.ones(len(m)), 2.5 * (3 * m**2 - 1)])
    for a, b in groups:
        d, r = (q[a:b].sum(0)[: step * far].reshape(far, step, -1).sum(1) for q in (D, R))
        x = d / np.maximum(r, 1e-9) - 1
        out.append((x[:, None, :] * L[None]).mean(2).T)
    return np.array(out)


def where(which, i, folder):
    b, _, m = which.partition('+')
    return (
        folder + '/catalogs'
        if which == 'real'
        else folder + ('/' + MAPS[m] if m else '') + '/mocks/%s/%04d' % (b, i)
    )


def base(n):
    return 'thin' if n.startswith('BOSS') else 'abacus'


OURS = (
    'BGS20',
    'BOSS1',
    'BOSS2',
)  # samples whose official mocks, or the stand-in made of them, cluster 8% to 12% less than the real galaxies
RULER = os.environ.get('RULER', 'r00')
PAIRS = tuple(('r%02d' % j, 'r%02d' % (j + 1)) for j in range(1, 14, 2))
FIBRES = ('BGS20', 'BGS', 'LRG1', 'LRG2', 'LRG+ELG')


def ruler(n):
    return (
        'r00' if RULER == 'r00' else 'c000' if n in OURS and RULER != 'old' else base(n)
    )  # the simulated surveys that say what to expect


def own(w):
    return (
        w[0] in 'rwud' and w[1:].isdigit() or w == 'c000'
    )  # surveys of our own: number 12 is what observer 2 sees in phase 1


def surveys_of(w):
    return [10 * p + v for p in range(6 if w == 'c000' else 25) for v in range(4)] if own(w) else range(25)


def kin(w, i, j):
    return (
        i // 10 == j // 10 if own(w) else i == j
    )  # observers in the same simulation see partly the same voids


def shape(folder, n, k):
    """of the clear voids of one list: how fast the density rises along the line of sight, over the mean of all directions, less 1"""
    r = []
    for c in CAPS:
        f = folder + '/%s_%s_%s.fits' % (n, c, k)
        if os.path.exists(f):
            t = Table.read(f)
            ok = np.asarray(t['clear'])
            L, m = (
                np.stack([np.asarray(t[a + str(j)], 'f8')[ok] for j in (1, 2, 3)]) for a in ('curve', 'mu')
            )
            r.append(3 * (L * m**2).sum(0) / L.sum(0) - 1)
    return np.concatenate(r).mean()


def vector(S, q):
    return np.concatenate(
        [moments(*S[k][:2], q['groups'], q['step'], q['far'])[:, list(q['ell'])].ravel() for k in q['kinds']]
        + ([[S[k][3] for k in q['kinds']]] if q['shapes'] else [])
    )


def grab(job):
    which, i, n, folder = job
    d = where(which, i, folder)
    return {k: (*stack(d, n, k), shape(d, n, k)) for k in KINDS}


class Sample:
    """all stacks of one sample: DESI's simulations or the stand-in (B), our own surveys (N), those that teach the answers with all their variants (S), the fast mocks (F), the other recipes (H), and DESI's mocks as if its fibres could reach every galaxy
    (W). like: the same sample, for the parts that don't change"""

    def __init__(s, n, folder, workers=32, answers=ANSWERS, like=None):
        s.n, s.folder, b = n, folder, base(n)
        s.teacher = t = ruler(n) if answers == 'own' else b
        s.pars = [
            tuple(x.replace('+', '-') if answers == 'moved' and isinstance(x, str) else x for x in p)
            for p in PARS
        ]
        s.fast = 'patchy' if n.startswith('BOSS') else 'abacus' if n in ('SDSS', 'BGS20') else 'ez'
        have = lambda w, ids: [
            i
            for i in ids
            if all(os.path.exists(where(w, i, folder) + '/%s_%s_%s.npz' % (n, CAPS[0], k)) for k in KINDS)
        ]
        with ProcessPoolExecutor(workers) as ex:
            get = lambda w, ids: (
                lambda ids: dict(zip(ids, ex.map(grab, [(w, i, n, folder) for i in ids], chunksize=4)))
            )(have(w, ids))
            if like:
                s.B, s.N, s.F, s.C, s.H, s.W = like.B, like.N, like.F, like.C, like.H, like.W
            else:
                s.H = {r: get(r, surveys_of(r)) for q in PAIRS for r in q} if RULER == 'r00' else {}
                s.W = (
                    get('whole', [i + 100 * j for i in range(25) for j in range(4)])
                    if RULER == 'r00' and n in FIBRES
                    else {}
                )
                s.B = get(b, range(25))
                s.N = get(ruler(n), surveys_of(ruler(n))) if own(ruler(n)) else {}
                s.F = list((get(s.fast, range(1, 2049)) if s.fast != 'abacus' else s.B).values())
                s.C = list(
                    (get('cut', range(1, 2049)) if n.startswith('BOSS') and RULER != 'r00' else {}).values()
                )
            s.S = {'': s.N if own(t) else s.B} | {
                v: get(t + v, surveys_of(t)) for v in tuple(VARIANTS) + tuple('+' + m for m in MAPS)
            }
        s.z = like.z if like else s.redshift('real', 0) if have('real', [0]) else s.redshift(b, 0)

    def redshift(s, which, i):
        """the mean redshift of the voids"""
        z = v = 0
        for c in CAPS:
            for k in KINDS:
                f = where(which, i, s.folder) + '/%s_%s_%s.npz' % (s.n, c, k)
                if os.path.exists(f):
                    q = np.load(f)
                    z += q['z'].sum()
                    v += q['voids'].sum()
        return z / v


def inverse(M, mix, more=None):
    """of the scatter of the mocks M (one row each), its correlations drawn towards zero by the share mix, so that few mocks are enough. more: other errors, on top"""
    s = M.std(0, ddof=1)
    ok = s > 0.05 * np.median(s[s > 0])
    s = np.where(ok, s, 1e6)
    C = np.atleast_2d(
        np.corrcoef(((M - M.mean(0)) / s + 1e-12 * np.random.default_rng(1).normal(size=M.shape)).T)
    )
    C[~ok] = 0
    C[:, ~ok] = 0
    C = (1 - mix) * C
    C[np.diag_indices(len(C))] = 1
    return np.linalg.inv(C + (0 if more is None else more / s[:, None] / s[None])) / s[:, None] / s[None]


class Reader:
    """one way (q) to read the stacks of one sample: numbers p = A T I (stack - reference), with the answers T of the simulations, the inverse I of the scatter, and A chosen so that a change comes back as large as it is.
    The noise of the answers must not count as an answer: A comes from the answers of each simulation against those of all others
    """

    def __init__(s, S, q, mix=0.3):
        s.q = q = MAIN | q
        s.S = S
        s.mix = mix
        P = [S.pars[j] for j in q['pars']]
        s.names = [p[0] for p in P]
        s.X = {v: {i: vector(x, q) for i, x in d.items()} for v, d in S.S.items()}
        s.M = np.array([vector(x, q) for x in S.F])
        s.limit = np.array([(1 / q['limit'] ** 2 if p[0] == 'h' and q['limit'] else 0.0) for p in P])
        s.far = np.array([p[3] / 2 if p[1] else 0.0 for p in P])
        s.ids = [i for i in s.X[''] if all(i in s.X[v] for p in P for v in p[1:3])]
        X = lambda v: np.array([s.X[v][i] for i in s.ids])
        s.D = np.array([(X(hi) - X(lo)) / st for _, lo, hi, st in P]).swapaxes(0, 1)
        s.T = s.D.mean(0)
        far = np.array([[not kin(S.teacher, i, j) for j in s.ids] for i in s.ids], 'f8')
        s.L = np.einsum('ij,jak->iak', far / far.sum(1)[:, None], s.D)
        s.Q = np.array(
            [
                ((X(hi) + X(lo)) / 2 - X('')).mean(0) / (st / 2) ** 2 if lo else 0 * s.T[0]
                for _, lo, hi, st in P
            ]
        )
        s.halos = np.array([s.recipes(a, b) for a, b in PAIRS if a in S.H and S.H[a] and S.H[b]]).reshape(
            -1, s.M.shape[1]
        )
        s.more = s.halos.T @ s.halos
        s.I = inverse(s.M, mix, s.more)
        s.F = s.fisher(s.I)
        s.A = np.linalg.inv(s.F + np.diag(s.limit))
        s.R = s.A @ s.F  # Q: how the answers bend, where a number was changed both ways
        s.one = np.array([float(p[0] == 'b') for p in P])
        s.sims = np.array([vector(x, q) for x in S.B.values()]).reshape(-1, s.M.shape[1])
        s.mean = s.sims.mean(0) if len(s.sims) else s.M.mean(0)
        s.cut = np.array([vector(x, q) for x in S.C]) if S.C else None
        s.new = {i: vector(x, q) for i, x in S.N.items()}
        W = {}
        [W.setdefault(i % 100, []).append(vector(x, q)) for i, x in S.W.items() if i % 100 in S.B]
        E = {}
        [
            E.setdefault(i // 10, []).append(x - s.new[i])
            for i, x in s.X.get('-early', {}).items()
            if i in s.new and os.environ.get('EARLY') != 'no'
        ]
        s.lack = np.array(
            [vector(S.B[i], q) - np.mean(x, 0) for i, x in W.items()] or [np.mean(x, 0) for x in E.values()]
        )
        s.ref = (
            np.mean(list(s.new.values()), 0) + (s.lack.mean(0) if len(s.lack) else 0)
            if s.new
            else s.mean if s.cut is None else s.M.mean(0) + s.mean - s.cut.mean(0)
        )

    def recipes(s, a, b):
        """half the difference between two recipes that change the same thing in opposite directions, in the same simulations and for the same observers"""
        ids = [i for i in s.S.H[a] if i in s.S.H[b]]
        return np.mean([vector(s.S.H[b][i], s.q) - vector(s.S.H[a][i], s.q) for i in ids], 0) / 2

    def fisher(s, I):
        return np.einsum('iak,kl,ibl->ab', s.L, I, s.D) / len(s.ids)

    def __call__(s, x, ref=None, T=None, bend=False):
        """bend: with the second order of the answers, as far as they were tested"""
        d = np.atleast_2d(x) - (s.ref if ref is None else ref)
        W = (s.A @ (s.T if T is None else T) @ s.I).T
        p = d @ W
        if bend:
            p = (d - np.clip(p, -s.far, s.far) ** 2 @ s.Q) @ W
        return p + s.one

    def scatter(s, folds=10):
        """the readings of the fast mocks, each with weights that it has no part in, and what is left of it after the best fit"""
        out = np.zeros((len(s.M), len(s.T) + 1))
        for k in range(folds):
            t = np.arange(len(s.M)) % folds == k
            I = inverse(s.M[~t], s.mix, s.more)
            A = np.linalg.inv(s.fisher(I) + np.diag(s.limit))
            d = s.M[t] - s.M[~t].mean(0)
            p = d @ (A @ s.T @ I).T
            r = d - p @ s.T
            out[t] = np.c_[p + s.one, ((r @ I) * r).sum(1)]
        return out

    def parts(s, f):
        """the error of one survey in five parts: the scatter of the fast mocks (chance), what the limit on h leaves open, the noise of the reference, that of the correction for what our surveys lack (lost fibres, BOSS's early region), and how the galaxies sit in their halos"""
        few = lambda x: s(x, x.mean(0)).var(0, ddof=1) / len(x)
        none = np.zeros(len(s.R))
        open_ = sum(((s.R - np.eye(len(s.R)))[:, j] ** 2 / s.limit[j] for j in np.flatnonzero(s.limit)), none)
        ref, lost = none, few(s.lack) if len(s.lack) > 1 else none
        if s.new:
            D = {}
            [D.setdefault(i // 10, []).append(s(x)[0]) for i, x in s.new.items()]
            D = np.array([np.mean(d, 0) for d in D.values()])
            ref = D.var(0, ddof=1) / len(D)  # observers in the same simulation see partly the same voids
        else:
            ref = few(s.sims) + (0 if s.cut is None else few(s.cut) + few(s.M))
        return np.array([f[:, :-1].var(0, ddof=1), open_, ref, lost, (s.shifts() ** 2).sum(0)]) ** 0.5

    def error(s, f):
        return (s.parts(f) ** 2).sum(0) ** 0.5

    def again(s):
        return (
            s(np.array(list(s.new.values()))) if s.new else s(s.sims, s.mean)
        )  # the readings of the surveys that all samples share: how far the errors of two samples go together

    def shifts(s):
        return s.halos @ (s.A @ s.T @ s.I).T  # what each pair of recipes does to the numbers

    def left(s, x, ref=None):
        d = np.atleast_2d(x) - (s.ref if ref is None else ref)
        r = d - d @ (s.A @ s.T @ s.I).T @ s.T
        return ((r @ s.I) * r).sum(1)


# ---------------------------------------------------------------- what we expect
def E(z, om):
    return np.sqrt(om * (1 + z) ** 3 + 1 - om)


def F_AP(z, om=surveys.OM):
    from scipy.integrate import quad

    return quad(lambda q: 1 / E(q, om), 0, z)[0] * E(z, om)


def D_M(z, om=surveys.OM):
    return F_AP(z, om) / E(z, om)


def truth(v, z, n):
    """b, e and a of a variant of the simulations, as they look in our map, or (+) as the unchanged ones look in another map"""
    q = VARIANTS.get('-' + v[1:], {})
    e, a = q.get('eps', 0.0), q.get('iso', 0.0)
    if v[0] == '-':
        return (
            q.get('v', 1.0),
            F_AP(z, q['om']) / F_AP(z) - 1 if 'om' in q else e,
            D_M(z) / D_M(z, q['om']) - 1 if 'om' in q else a,
        )
    return (
        (1.0, F_AP(z) / F_AP(z, q['om']) - 1, D_M(z, q['om']) / D_M(z) - 1)
        if 'om' in q
        else (
            1.0,
            e,
            (1 + a) * (surveys.dist(z) / surveys.dist(np.array(surveys.SLICES[n][1:])).mean()) ** e - 1,
        )
    )


def spread(w, p):
    """the mean of what the single simulations w say, and its error"""
    g = {}
    [g.setdefault(i // 10 if own(w) else i, []).append(x) for i, x in p.items()]
    x = np.array([np.mean(v, 0) for v in g.values()])
    return x.mean(0), x.std(0, ddof=1) / len(x) ** 0.5


def enough(S, q):
    return sum(all(i in S.S[v] for j in (MAIN | q)['pars'] for v in S.pars[j][1:3]) for i in S.S['']) > 5


def forecast(S):
    for name, q in CHOICES.items():
        if not enough(S, q):
            continue
        r = Reader(S, q)
        f = r.scatter()
        s = r.error(f)
        print(
            '%-8s z = %.2f %-14s b ± %.3f, e ± %.4f, the scatter alone %.3f and %.4f (correlation %+.2f), the recipes %.3f and %.4f | %d fast mocks, %d simulations'
            % (
                S.n,
                S.z,
                name,
                s[0],
                s[1],
                *f[:, :2].std(0, ddof=1),
                np.corrcoef(f[:, 0], f[:, 1])[0, 1],
                *(r.shifts()[:, :2] ** 2).sum(0) ** 0.5,
                len(r.M),
                len(r.ids),
            ),
            flush=True,
        )


def line(names, x, s=None):
    return ', '.join(
        ('%s %.3f' if n == 'b' else '%s %+.2f' if n == 'h' else '%s %+.4f') % (n, y)
        + ('' if s is None else (' ± %.3f' if n == 'b' else ' ± %.2f' if n == 'h' else ' ± %.4f') % s[j])
        for j, (n, y) in enumerate(zip(names, x))
    )


def test(S, name='main'):
    r = Reader(S, CHOICES[name])
    f = r.scatter()
    err = r.error(f)
    m = len(r.ids)
    print(
        '--- %s, z = %.2f, %s: b ± %.3f, e ± %.4f, %d fast mocks, %d simulations'
        % (S.n, S.z, name, err[0], err[1], len(r.M), m)
    )
    mean = {i: np.mean([x for j, x in r.X[''].items() if not kin(S.teacher, i, j)], 0) for i in r.ids}
    P = {
        v: {i: r(x, mean[i], r.L[r.ids.index(i)])[0] for i, x in d.items() if i in mean}
        for v, d in r.X.items()
    }
    bent = {
        v: {i: r(x, mean[i], r.L[r.ids.index(i)], True)[0] for i, x in d.items() if i in mean}
        for v, d in r.X.items()
    }
    b = np.array(list(P[''].values()))
    own = spread(S.teacher, P[''])
    print(
        '  the simulations themselves (%s): ' % S.teacher
        + line(r.names, *own)
        + ' | scatter of one: %.3f, %.4f' % tuple(b[:, :2].std(0, ddof=1))
    )
    for v, p in P.items():
        if not v or len(p) < 3:
            continue
        d, s = spread(S.teacher, {i: p[i] - P[''][i] for i in p})
        t = truth(v, S.z, S.n)
        h = r.R[:2, r.names.index('h')] if v == '-hot' and 'h' in r.names else (0, 0)
        print(
            '  %-7s %s (should be b %.2f, e %+.4f, a %+.4f)   against the same %d simulations unchanged. With bent answers: b %.3f, e %+.4f'
            % (
                v,
                line(r.names, r.one + d, s),
                t[0] + h[0],
                t[1] + h[1],
                t[2],
                len(p),
                *(r.one + np.mean([bent[v][i] - bent[''][i] for i in p], 0))[:2],
            )
        )
    if S.fast != 'abacus':
        x = r(r.M)
        s = (
            x.var(0, ddof=1) / len(x)
            + own[1] ** 2
            + (0 if r.cut is None else r(r.cut).var(0, ddof=1) / len(r.cut))
        ) ** 0.5
        print(
            '  the fast mocks, read with the simulations: '
            + line(r.names, x.mean(0), s)
            + (
                ''
                if r.cut is None
                else ' (without the correction for the smaller sky: %s)'
                % line(r.names, r(r.M, r.mean).mean(0))
            )
        )
    for a, b in PAIRS:  # the other recipes, read as if they were r00
        for w in (a, b):
            ids = [i for i in S.H.get(w, {}) if i in r.new]
            if ids:
                x = {i: r(vector(S.H[w][i], r.q), r.new[i])[0] - r.one for i in ids}
                print(
                    '  the recipe %s read with r00: ' % w
                    + line(r.names, r.one + spread(w, x)[0], spread(w, x)[1])
                    + ', what is left %.1f'
                    % (r.left(np.mean([vector(S.H[w][i], r.q) - r.new[i] for i in ids], 0), 0 * r.ref)[0])
                )
    if len(r.lack):
        x = r(r.lack, 0 * r.ref) - r.one
        print(
            "  %s: " % ("DESI's fibres" if S.n in FIBRES else 'the region that BOSS observed first')
            + line(r.names, r.one + x.mean(0), x.std(0, ddof=1) / len(x) ** 0.5)
        )
    if S.H and S.B:
        W = r.sims if S.n not in FIBRES else r.sims - r.lack.mean(0) if len(r.lack) else r.sims
        x = r(W, np.mean(list(r.new.values()), 0))
        print(
            "  DESI's own mocks (%s), without the fibres' effect, read with our surveys: " % base(S.n)
            + line(r.names, x.mean(0), x.std(0, ddof=1) / len(x) ** 0.5)
            + ', what is left %.1f' % r.left(W.mean(0), np.mean(list(r.new.values()), 0))[0]
            + ' | twice the errors for our surveys, the fibres and the recipes: %.3f and %.4f'
            % tuple(2 * (r.parts(f)[2:] ** 2).sum(0)[:2] ** 0.5)
        )
    return f


def real(S, out):
    """the real survey. The reference is the mean of the simulations. For BOSS, whose stand-in covers less of the sky, that of its own mocks, plus the difference between the stand-in and the same mocks on the stand-in's sky"""
    x0 = grab(('real', 0, S.n, S.folder))
    out[S.n + '|z'] = S.z
    for name, q in CHOICES.items():
        if not enough(S, q):
            continue
        r = Reader(S, q)
        x = vector(x0, r.q)
        f = r.scatter()
        s = r.error(f)
        p = r(x)[0]
        left = r.left(x)[0]
        o = r(x, r.M.mean(0))[0]
        k = '%s|%s|' % (S.n, name)
        out.update(
            {
                k + 'fit': p,
                k + 'error': s,
                k + 'parts': r.parts(f),
                k + 'scatter': f,
                k + 'left': left,
                k + 'x': x,
                k + 'mean': r.ref,
                k + 'std': r.M.std(0, ddof=1),
                k + 'answers': r.T,
                k + 'fast': o,
                k + 'response': r.R,
                k + 'sims': r.again(),
                k + 'detailed': r(r.sims, r.mean),
                k + 'halos': r.shifts(),
                k + 'lack': r(r.ref, r.ref - r.lack.mean(0))[0] - r.one if len(r.lack) else 0 * p,
            }
        )
        print(
            '%-8s z = %.2f %-14s %s (correlation of b and e %+.2f) | what is left %.0f, in the mocks %.0f ± %.0f, %.2f of them worse | against the mean of the fast mocks: b %.3f, e %+.4f | with bent answers: b %.3f, e %+.4f | of the errors, recipes %.3f and %.4f; what our surveys lack shifts by %+.3f and %+.4f'
            % (
                S.n,
                S.z,
                name,
                line(r.names, p, s),
                np.corrcoef(f[:, 0], f[:, 1])[0, 1],
                left,
                f[:, -1].mean(),
                f[:, -1].std(ddof=1),
                (f[:, -1] > left).mean(),
                o[0],
                o[1],
                *r(x, bend=True)[0][:2],
                *(r.shifts()[:, :2] ** 2).sum(0) ** 0.5,
                *out[k + 'lack'][:2],
            ),
            flush=True,
        )


if __name__ == '__main__':
    job, folder = sys.argv[1], sys.argv[-1]
    out = {}
    os.makedirs(folder + '/growth', exist_ok=True)
    for n in [n for n in SAMPLES if n in os.environ.get('ONLY', n).split(',')]:
        S = Sample(n, folder)
        if job == 'forecast':
            forecast(S)
        if job == 'test':
            for name in ('main', 'motions known', 'motions free'):
                if enough(S, CHOICES[name]):
                    out[n + '|' + name] = test(S, name)
        if job == 'real':
            real(S, out)
    if out:
        np.savez(folder + '/growth/%s%s.npz' % (job, '' if len(CAPS) > 1 else '_' + CAPS[0]), **out)
