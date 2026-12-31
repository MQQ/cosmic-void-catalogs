"""Two checks of the AP test, planned before the first look at the real surveys. They were run after it, on 28 December 2026.

1. Other maps. Galaxies have redshifts, and a map needs an assumed universe. Here the real surveys, and the simulated ones that say what to expect, go through maps with matter density 0.27 and 0.37 instead of 0.3152,
   and the finder searches all of them again. The stretch must stay the same, because survey and simulation go through the same wrong map. A control: the real voids in the wrong map, read with the simulations in the
   right one, must show the stretch between the two maps, which we know.
2. Across the sky. Motions and a wrong map act along the line of sight. Nothing tells north from east, so the voids must not look stretched in one direction across the sky against the other. Read like the real test, once
   for north-south against east-west, and once for the two diagonals. To know what such a stretch would do, simulated surveys were stretched by 5% along the axis of the sky, and searched again.

Rules, written down before any of the two was read from the real surveys (they were committed first, see the history of this file):
1. Passed if in both maps the stretch, averaged over the eight samples, moves by less than twice its scatter in the simulated surveys and by less than half the error of the result (0.0113), and if the eight moves
   together are not rarer than 1% by chance.
2. Passed if both averages over the eight samples lie within twice their error of zero, and if the 16 numbers together are not rarer than 1% by chance.
If a check fails, the failure is reported, and nothing in growth.py is changed to repair it.
Outcome, 28 December 2026, 23:13 UTC: both failed (output/ap_checks.txt). 1. With 0.27 the average stretch moves by -0.0085 +- 0.0035, with 0.37 by +0.0024 +- 0.0039, which passes. 2. North against east -0.0200 +- 0.0077 (voids look
longer from east to west), the diagonals +0.0082 +- 0.0075, which passes. Where it comes from: ap_why.py.

The simulated surveys of the first check showed, before the real ones were read, that growth.py's answers to a stretch are wrong for BOSS2: moving the galaxies of a mock also moves the ends of the sample and its falling
density, which in a real survey stay fixed in redshift. 'answers' compares them with answers from maps that are stretched instead. Rule, also written down before the real surveys were read with the new answers: the new ones
are taken for all samples if in both maps they bring the eight simulated samples closer to the known stretch (the rms miss in the last lines). Both results are reported in any case.
Outcome: they do (0.0099 instead of 0.0115, and 0.0076 instead of 0.0221). But BOSS2's error grew from 0.021 to 0.073, because its stand-in covers only 40% of BOSS's sky, so that its answers are noisy, and because the right answers
to a stretch and to a change of size look much alike. Our own surveys (c000), which already say what to expect for BGS20 and BOSS, have the whole sky. Second rule, written down before they were tried and before any real survey was
read: these three samples take all their answers from our own surveys if that brings the eight samples at least as close to the known stretch, both maps together. Rules 1 and 2 then use the new error of the result.
Outcome: it does (rms miss 0.0063, against 0.0086 with DESI's mocks and the stand-in, and 0.0175 at first). growth.py uses these answers now. The error of the result is 0.0119, so half of it is 0.0060.

    python ap_checks.py small 0.27 /data                       the real surveys in another map                  -> /data/om0.27/small
    python ap_checks.py map 0.27 abacus 3 LRG1 <work> /data    one sample of one survey, searched in that map   -> /data/om0.27/mocks/abacus/0003 (real: /data/om0.27/catalogs)
    python ap_checks.py sky ez 17 <work> /data                 the galaxies around the voids that we have, by the angle to five directions    -> /data/sky/ez/0017.npz
    python ap_checks.py pole abacus 3 LRG1 <work> /data        a simulated survey stretched along the axis of the sky, and searched again      -> /data/sky/abacus-pole/0003_LRG1.npz
    python ap_checks.py map tall abacus 3 LRG1 <work> /data    the same with the map itself stretched (STRETCHED)          -> /data/map-tall/mocks/abacus/0003. growth.py learns from these
    python ap_checks.py map few abacus 3 LRG1 <work> /data     the same with a tenth of the galaxies left out: what the density alone does     -> /data/map-few/mocks/abacus/0003. For ap_why.py
    python ap_checks.py answers /data                          are the answers to a stretch right? Simulated surveys only
    python ap_checks.py expect /data                           what the simulated surveys say: the error of each check, and whether it works
    python ap_checks.py real /data                             the real surveys"""

import os
import sys

if __name__ == '__main__' and sys.argv[1] in ('small', 'map') and sys.argv[2][0] == '0':
    os.environ['OM'] = sys.argv[2]  # before surveys.py reads it
import time
import shutil
import contextlib
import numpy as np
import numba as nb
import surveys
import catalog
import voids
import mocks
import job
import growth
from outline import Outline
from stats import DR, NMU
from surveys import CAPS

MAPS = ('0.27', '0.37')
KINDS = growth.KINDS
SAMPLES = growth.SAMPLES
NR = 32
EPS = 0.05  # distances to 96 Mpc/h, as growth.py uses them
RULERS = {
    'abacus': ('SDSS', 'BGS', 'LRG1', 'LRG2', 'LRG+ELG'),
    'c000': growth.OURS,
    'r00': SAMPLES,
    'real': SAMPLES,
}  # the simulated surveys that growth.py compares each real one with: abacus and c000 until 28 December 2026, then r00

# ---------------------------------------------------------------- other maps


def small(folder):
    """the real surveys' small files for another map: the same galaxies on the same sky, and their expected density made again"""
    out = surveys.source(folder)
    assert out != folder
    for k in ('SDSS', 'BGS20', 'BGS', 'BOSS', 'LRG', 'ELG'):
        if k not in os.environ.get('ONLY', k).split(','):
            continue
        if k == 'BOSS':
            surveys.save(out, k, *surveys.boss(folder))
            continue
        S = [np.load(folder + '/small/%s_%s.npz' % (k, c)) for c in CAPS]
        surveys.save(
            out,
            k,
            [list(s['g'].astype('f8')) for s in S],
            [s['place'].astype('f8') for s in S],
            S[0]['region'],
        )


STRETCHED = {'flat': (-0.05, 0.0), 'tall': (0.05, 0.0), 'near': (0.0, -0.03), 'wide': (0.0, 0.03)}


def stretched(name, n):
    """the map itself stretched, by 5% along the line of sight around the middle of the sample n, or by 3% in all directions. The galaxies keep their redshifts, so the ends of the sample and its density stay as they are. In
    mocks.VARIANTS the galaxies move instead, and new ones come into the sample"""
    e, a = STRETCHED[name]
    at = float(np.mean(surveys.dist(np.array(surveys.SLICES[n][1:]))))
    surveys._d = (1 + a) * at * (surveys._d / at) ** (1 + e)
    home = surveys.home
    surveys.home = lambda f: home(f) + '/map-' + name


FEW = 0.1


def few(which, i):
    """a tenth of a simulated survey's galaxies left out, in the same map: the answer to the density of the galaxies alone"""
    home = surveys.home
    surveys.home = lambda f: home(f) + '/map-few'
    real = surveys.save

    def save(folder, kind, gals, *a, **k):
        real(
            folder,
            kind,
            [
                (lambda q: [np.asarray(y)[q] for y in x])(
                    np.random.default_rng([i, c, len(kind), 23]).random(len(x[2])) > FEW
                )
                for c, x in enumerate(gals)
            ],
            *a,
            **k,
        )

    mocks.save = save


def between(om, z):
    """how much longer things look along the line of sight in the map with matter density om than in ours"""
    return growth.F_AP(z) / growth.F_AP(z, float(om)) - 1


# ---------------------------------------------------------------- across the sky


def directions(c):
    """at each place: the line of sight, north, east, and the two diagonals between these"""
    n = c / np.sqrt((c**2).sum(1))[:, None]
    q = np.hypot(n[:, 0], n[:, 1])
    e = np.stack([-n[:, 1] / q, n[:, 0] / q, 0 * q], 1)
    m = np.cross(n, e)
    h = 0.5**0.5
    return np.stack([n, m, e, (m + e) * h, (m - e) * h], 1)


@nb.njit(cache=True, parallel=True)
def _around(c, u, x, w, st, lo, cs, m0, m1, m2, dr, nr, nmu, nt):
    H = np.zeros((nt, 5, nr, nmu))
    R = dr * nr
    s = int(np.ceil(R / cs))
    for t in nb.prange(nt):
        for v in range(t, len(c), nt):
            a0 = int((c[v, 0] - lo[0]) / cs)
            b0 = int((c[v, 1] - lo[1]) / cs)
            c0 = int((c[v, 2] - lo[2]) / cs)
            for a in range(max(a0 - s, 0), min(a0 + s + 1, m0)):
                for b in range(max(b0 - s, 0), min(b0 + s + 1, m1)):
                    q0 = (a * m1 + b) * m2
                    u0 = max(c0 - s, 0)
                    u1 = min(c0 + s + 1, m2)
                    if u1 <= u0:
                        continue
                    for q in range(st[q0 + u0], st[q0 + u1]):
                        e0 = x[q, 0] - c[v, 0]
                        e1 = x[q, 1] - c[v, 1]
                        e2 = x[q, 2] - c[v, 2]
                        r = np.sqrt(e0 * e0 + e1 * e1 + e2 * e2)
                        if r < R:
                            i = int(r / dr)
                            f = nmu / max(r, 1e-9)
                            for j in range(5):
                                H[
                                    t,
                                    j,
                                    i,
                                    min(
                                        int(abs(e0 * u[v, j, 0] + e1 * u[v, j, 1] + e2 * u[v, j, 2]) * f),
                                        nmu - 1,
                                    ),
                                ] += w[q]
    return H


def around(p, c, curve, axes, clear, full, thin=2):
    """the galaxies and the expected galaxies around the voids at c by the angle to the five directions, and the sum of the shapes of the clear voids along them (growth.shape)"""
    u = directions(c)
    k = clear & full
    L = np.asarray(curve, 'f8')
    sh = 3 * np.einsum('vj,vja->va', L, np.einsum('vjx,vax->vja', axes, u) ** 2) / L.sum(1)[:, None] - 1
    out = dict(shape=sh[clear].sum(0), n=clear.sum(), voids=k.sum(), north=(u[k, 1, 2] ** 2).sum())
    for name, x, w in (('D', p.g, p.wg), ('R', p.r[::thin], p.wr[::thin] * p.wr.sum() / p.wr[::thin].sum())):
        lo = np.minimum(x.min(0), c.min(0)) - 1.0
        cs = 24.0
        m = np.ceil((np.maximum(x.max(0), c.max(0)) + 1 - lo) / cs).astype(int)
        st, o = voids._cells(x, lo, cs, *m)
        out[name] = _around(c[k], u[k], x[o], np.asarray(w)[o], st, lo, cs, *m, DR, NR, NMU, voids.NT).sum(0)
    return out


class Tilted(Outline):
    """the outline of a survey whose map is stretched along the axis of the sky"""

    def __init__(s, o, eps):
        super().__init__(o.sky, o.r0, o.r1)
        s.eps = eps
        s.m = np.array([1, 1, 1 / (1 + eps)])

    def inside(s, x):
        return super().inside(x * s.m)

    def volume(s):
        return super().volume() * (1 + s.eps)


def ready(which, i, names, work, folder):
    """the small files of a survey"""
    if which == 'real':
        return folder
    src = work + '/%s%04d_%s' % (which, i, names[0])
    shutil.rmtree(src, ignore_errors=True)
    mocks.small(which, i, src, folder, {k for n in names for k in surveys.SLICES[n][0]})
    return src


def big(n, cap):
    return job.turn('big', job.BIG) if n == 'LRG+ELG' and cap == 'NGC' else contextlib.nullcontext()


def keep(f, out):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f + '.tmp.npz', **{k: np.asarray(v, 'f4') if np.ndim(v) == 3 else v for k, v in out.items()})
    os.rename(f + '.tmp.npz', f)


def sky(which, i, work, folder):
    from astropy.table import Table

    home = surveys.home(folder)
    f = home + '/sky/%s/%04d.npz' % (which, i)
    d = growth.where(which, i, home)
    t0 = time.time()
    names = [
        n
        for n in (RULERS[which] if which == 'c000' else SAMPLES)
        if os.path.exists(d + '/%s_NGC_small.npz' % n)
    ]
    if os.path.exists(f):
        return
    src = ready(which, i, names, work, folder)
    out = {}
    for n in names:
        for c in CAPS:
            if not os.path.exists(d + '/%s_%s_small.npz' % (n, c)):
                continue
            with big(n, c):
                p = surveys.load(n, c, src)
                S = voids.Sample(p.g, p.r, p.wg, p.wr, p.outline)
                for k in KINDS:
                    g = d + '/%s_%s_%s' % (n, c, k)
                    if not os.path.exists(g + '.fits'):
                        continue  # too thin for a single void
                    t = Table.read(g + '.fits')
                    if not len(t):
                        continue
                    x = np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1)
                    L = np.stack([np.asarray(t['curve%d' % j], 'f8') for j in (1, 2, 3)], 1)
                    ax = S.shape(x, float(t['sigma'][0]), L)[1]
                    q = around(
                        p, x, L, ax, np.asarray(t['clear']), np.isfinite(np.asarray(t['r_half'], 'f8'))
                    )
                    old = np.load(g + '.npz')
                    a, b = (
                        np.abs(q[y][0] - old[y].astype('f8').sum(0)[:NR]).sum() / max(q[y][0].sum(), 1e-9)
                        for y in ('D', 'R')
                    )
                    m = np.r_[
                        0,
                        np.abs(catalog.tilt(x, ax)['mu1'] - np.asarray(t['mu1'], 'f8'))[
                            np.asarray(t['clear'])
                        ],
                    ]
                    print(
                        '%s %d %5.0f s %s %s %s: %d voids | against the stack that we have: galaxies %.1e, expected %.1e, axes %.1e (worst %.1e)'
                        % (which, i, time.time() - t0, n, c, k, q['voids'], a, b, np.median(m), m.max()),
                        flush=True,
                    )
                    assert max(a, b) < 1e-3 and np.quantile(m, 0.99) < 1e-2, 'not the same galaxies'
                    out.update({'%s_%s_%s_%s' % (n, c, k, y): v for y, v in q.items()})
                del p, S
    keep(f, out)
    if src != folder:
        shutil.rmtree(src, ignore_errors=True)


def pole(which, i, n, work, folder):
    f = surveys.home(folder) + '/sky/%s-pole/%04d_%s.npz' % (which, i, n)
    t0 = time.time()
    if os.path.exists(f):
        return
    src = ready(which, i, [n], work, folder)
    s = catalog.spacing(n, src) * (1 + EPS) ** (1 / 3)
    out = {}
    for c in CAPS:
        with big(n, c):
            p = surveys.load(n, c, src)
            p.outline = Tilted(p.outline, EPS)
            p.g[:, 2] *= 1 + EPS
            p.r[:, 2] *= 1 + EPS
            for k in KINDS:
                try:
                    v = voids.Sample(p.g, p.r, p.wg, p.wr, p.outline).find(
                        sigma=s if k == 'large' else 0.6 * s
                    )
                except Exception as e:
                    if n == 'SDSS' and c == 'SGC':
                        print('none', repr(e)[:80])
                        continue  # too thin for a single void
                    raise
                d = np.sqrt(((v['pos'] * p.outline.m) ** 2).sum(1))
                q = (d >= p.d0) & (d < p.d1)
                x = v['pos'][q]
                if not len(x):
                    continue
                m = catalog.measure(p, x, s)
                q = around(p, x, v['curvature'][q], v['axes'][q], m['clear'], np.isfinite(m['r_half']))
                out.update({'%s_%s_%s_%s' % (n, c, k, y): z for y, z in q.items()})
                print(
                    '%s-pole %d %5.0f s %s %s %s: %d voids'
                    % (which, i, time.time() - t0, n, c, k, q['voids']),
                    flush=True,
                )
            del p
    keep(f, out)
    shutil.rmtree(src, ignore_errors=True)


# ---------------------------------------------------------------- what comes out


def average(names, err, sims, H=None, part=None):
    """how the average weighs the samples, with the overlap of those that share space, and its error. H, part: what the recipes and other universes do, as in cosmology.py. Other universes count for the weights, but not in the error,
    so that the rules above don't get weaker by it"""
    import cosmology

    C = cosmology.together(names, err, sims, 0, H)
    W = np.linalg.solve(C + (0 if part is None else cosmology.common(*part)), np.ones(len(names)))
    W /= W.sum()
    return W, (W @ C @ W) ** 0.5


def chance(x2, n):
    from scipy.stats import chi2

    return chi2.sf(x2, n)


def answers(folder):
    """Which answers to a stretch are right: those of moved galaxies, those of stretched maps, or for our own three samples those of our own surveys in stretched maps? The simulated surveys in the maps of the first check
    say it: read with the right map, they must show the stretch between the maps, which we know. What a survey itself has taught is left out where it is read
    """
    names = {'moved': 'moved galaxies', 'maps': 'stretched maps', 'own': 'our own surveys'}
    tot = {}
    for n in SAMPLES:
        S = None
        w = growth.ruler(n)
        for k in names:
            if k == 'own' and w != 'c000':
                r, x = R
                tot.update({(k, om): tot[k, om] + [x[om]] if (k, om) in tot else [x[om]] for om in MAPS})
                continue
            S = growth.Sample(n, folder, answers=k, like=S)
            r = growth.Reader(S, {})
            s = r.error(r.scatter())
            old = r.new or r.X['']
            out = []
            R = r, {}
            L = lambda i: r.L[r.ids.index(i)] if S.teacher == w else r.T
            for om in MAPS:
                x = {i: growth.vector(growth.grab((w, i, n, folder + '/om' + om)), r.q) - old[i] for i in old}
                d, sd = growth.spread(w, {i: x[i] @ (r.A @ L(i) @ r.I).T for i in x})
                m = np.mean(list(x.values()), 0)
                _, e, a = growth.truth('+' + {'0.27': 'low', '0.37': 'high'}[om], S.z, n)
                off = m - e * r.T[1] - a * r.T[3]
                out.append(
                    'map %s: stretch %+.4f ± %.4f (should be %+.4f), scale %+.4f (%+.4f), motions %+.3f (0), not explained %.0f of %.0f'
                    % (om, d[1], sd[1], e, d[3], a, d[0], off @ r.I @ off, m @ r.I @ m)
                )
                tot.setdefault((k, om), []).append((d[1], e, s[1]))
                R[1][om] = tot[k, om][-1]
            print(
                '%-8s %-15s b ± %.3f, e ± %.4f | %s' % (n, names[k], s[0], s[1], ' | '.join(out)), flush=True
            )
    for k in names:
        for om in MAPS:
            q = np.array(tot[k, om])
            W = q[:, 2] ** -2.0
            print(
                'all eight, weighted by their errors, %-15s map %s: stretch %+.4f, should be %+.4f, rms miss of one sample %.4f'
                % (
                    names[k],
                    om,
                    (W * q[:, 0]).sum() / W.sum(),
                    (W * q[:, 1]).sum() / W.sum(),
                    ((q[:, 0] - q[:, 1]) ** 2).mean() ** 0.5,
                )
            )
        q = np.concatenate([tot[k, om] for om in MAPS])
        print(
            'all eight, %-15s both maps together: rms miss of one sample %.4f'
            % (names[k], ((q[:, 0] - q[:, 1]) ** 2).mean() ** 0.5)
        )


def maps(folder, real):
    """Survey and simulations change in the same way when the map changes? growth.py's reading is linear, so only the change of the 34 numbers matters: of the real survey, less the mean change of the simulated ones"""
    import cosmology

    D = {om: [] for om in MAPS}
    X = {om: [] for om in MAPS}
    z, single, sims, H, parts = [], [], [], [], cosmology.elsewhere(folder, SAMPLES)
    for n in SAMPLES:
        S = growth.Sample(n, folder)
        r = growth.Reader(S, {})
        w = growth.ruler(n)
        z.append(S.z)
        single.append(r.error(r.scatter()))
        sims.append(r.again())
        H.append(r.shifts())
        old = r.new or r.X['']
        read = (r.A @ r.T @ r.I).T
        x0 = growth.vector(growth.grab(('real', 0, n, folder)), r.q) if real else None
        for om in MAPS:
            there = folder + '/om' + om
            change = lambda v, i, x: ((growth.vector(growth.grab((v, i, n, there)), r.q) - x) @ read)[:2]
            ids = [i for i in old if os.path.exists(growth.where(w, i, there) + '/%s_NGC_small.npz' % n)]
            D[om].append({i: change(w, i, old[i]) for i in ids})
            X[om].append(change('real', 0, x0) if real else np.full(2, np.nan))
    W, err = zip(
        *[
            average(
                SAMPLES,
                [q[j] for q in single],
                [q[:, j : j + 1] for q in sims],
                np.array([h[:, j] for h in H]).T,
                parts[j],
            )
            for j in (0, 1)
        ]
    )
    for om in MAPS:
        t = np.array([between(om, q) for q in z])
        print(
            '--- matter density %s instead of %.4f: along the line of sight all looks longer by %s'
            % (om, surveys.OM, ', '.join('%s %+.2f%%' % (n, 100 * q) for n, q in zip(SAMPLES, t)))
        )
        M = [np.array(list(d.values())) for d in D[om]]
        same = lambda n, i, j: growth.kin(growth.ruler(n), i, j)
        L = [
            np.array([d[i] - np.mean([d[j] for j in d if not same(n, i, j)], 0) for i in d])
            for n, d in zip(SAMPLES, D[om])
        ]
        s = np.array([q.std(0, ddof=1) for q in L])
        mean = np.array([m.mean(0) for m in M])
        wrong = np.array(X[om])
        move = wrong - mean
        for a, n in enumerate(SAMPLES):
            print(
                '%-8s %d simulated surveys | in the wrong map, read with the right one, they show a stretch of %+.4f ± %.4f (should be %+.4f)'
                % (n, len(M[a]), mean[a, 1], s[a, 1] / len(M[a]) ** 0.5, t[a])
                + (', the real one %+.4f ± %.4f' % (wrong[a, 1], s[a, 1]) if real else '')
                + ' | with both in the same map the stretch moves by %s± %.4f, the motions by %s± %.3f'
                % (
                    *(
                        ('%+.4f ' % move[a, 1], s[a, 1], '%+.3f ' % move[a, 0], s[a, 0])
                        if real
                        else ('', s[a, 1], '', s[a, 0])
                    ),
                )
            )
        for j, name in ((1, 'stretch'), (0, 'motions')):
            v = 0
            for w in sorted({growth.ruler(n) for n in SAMPLES}):
                k = [a for a, n in enumerate(SAMPLES) if growth.ruler(n) == w]
                ids = [i for i in D[om][k[0]] if all(i in D[om][a] for a in k)]
                v = v + np.var(
                    [sum(W[j][a] * L[a][list(D[om][a]).index(i)][j] for a in k) for i in ids], ddof=1
                )
            x2 = ((move[:, j] / s[:, j]) ** 2).sum()
            print(
                'all eight, %s: moves by %s± %.4f, the error of the result itself is %.4f'
                % (name, '%+.4f ' % (W[j] @ move[:, j]) if real else '', v**0.5, err[j])
                + (', chi2 of the eight %.1f (chance %.2f)' % (x2, chance(x2, 8)) if real else '')
                + (
                    ' | control: in the wrong map, read with the right one, simulated %+.4f, %sshould be %+.4f'
                    % (
                        W[1] @ mean[:, 1],
                        'real %+.4f ± %.4f, ' % (W[1] @ wrong[:, 1], v**0.5) if real else '',
                        W[1] @ t,
                    )
                    if j
                    else ''
                )
            )


PAIRS = (('north against east', 1, 2), ('one diagonal against the other', 3, 4))


def across(q, n, pair):
    """18 numbers of one survey: the squash about one direction less that about the other, large and small voids, and the same for the shapes"""
    _, a, b = PAIRS[pair]
    S = {
        k: {
            y: sum(q['%s_%s_%s_%s' % (n, c, k, y)] for c in CAPS if '%s_%s_%s_%s' % (n, c, k, y) in q)
            for y in ('D', 'R', 'shape', 'n', 'north', 'voids')
        }
        for k in KINDS
    }
    m = {
        k: growth.moments(
            S[k]['D'].astype('f8'), S[k]['R'].astype('f8'), [(j, j + 1) for j in range(5)], 4, 8
        )[:, 1]
        for k in KINDS
    }
    return np.concatenate(
        [m[k][a] - m[k][b] for k in KINDS]
        + [[(S[k]['shape'][a] - S[k]['shape'][b]) / S[k]['n'] for k in KINDS]]
    ), EPS * sum(S[k]['north'] for k in KINDS) / sum(S[k]['voids'] for k in KINDS)


def null(folder, real):
    from types import SimpleNamespace
    import glob

    los = {
        n: growth.Reader(growth.Sample(n, folder), {}).T[1][np.r_[8:16, 24:32, 32, 33]] * 1.5 for n in SAMPLES
    }
    growth.vector = lambda x, q: x
    rows = {}

    def load(w, n, pole=''):
        return {
            int(os.path.basename(f)[:4]): dict(np.load(f))
            for f in sorted(glob.glob(folder + '/sky/%s%s/*%s.npz' % (w, pole, '_' + n if pole else '')))
            if '.tmp' not in f
        }

    held = {}
    for n in SAMPLES:
        w = growth.ruler(n)
        b = w if w == 'r00' else growth.base(n)
        fast = 'patchy' if n.startswith('BOSS') else 'abacus' if n in ('SDSS', 'BGS20') else 'ez'
        lost = w == 'r00' and n in growth.FIBRES
        use = {b, w, fast} | (
            {'abacus', 'whole'} if lost else set()
        )  # lost: what DESI's fibres do, from its own mocks with and without lost galaxies
        for v in use:
            held.setdefault(v, load(v, n))
        P = load(b, n, '-pole')
        N = {v: [{i: across(q, n, p)[0] for i, q in held[v].items()} for p in (0, 1)] for v in use}
        T = {i: (across(q, n, 0)[0] - N[b][0][i]) / across(q, n, 0)[1] for i, q in P.items() if i in N[b][0]}
        F = [x for p in (0, 1) for x in N[fast][p].values()]
        for p, (name, _, _) in enumerate(PAIRS):
            S = SimpleNamespace(
                pars=(('t', '', '-pole', 0.01),),
                teacher=b,
                B=N['abacus'][p] if lost else {} if b == 'r00' else N[b][p],
                S={'': N[b][p], '-pole': {i: N[b][p][i] + 0.01 * T[i] for i in T}},
                F=F,
                N=N[w][p] if growth.own(w) else {},
                C=[],
                H={},
                W=N['whole'][p] if lost else {},
            )
            r = growth.Reader(S, dict(pars=(0,), limit=None))
            f = r.scatter()
            s = r.error(f)[0]
            sims = r.again() if b == 'r00' else r(r.sims, r.mean)
            guide = np.array(list(N[w][p].values()))
            raw = r(guide, 0 * r.ref)[:, 0]
            t = los[n]
            same = (t @ r.I @ r.T[0]) / (t @ r.I @ t)
            x = across(dict(np.load(folder + '/sky/real/0000.npz')), n, p)[0] if real else None
            m = (r(x)[0, 0], r(x, 0 * r.ref)[0, 0], r.left(x)[0]) if real else (np.nan,) * 3
            rows[n, p] = (m[0], s, sims, m[1])
            left = f[:, -1]
            print(
                '%-8s %-31s ± %.4f' % (n, name, s)
                + (
                    ' the real survey %+.4f (without the simulations as a guide %+.4f), what is left %.0f, in the mocks %.0f ± %.0f'
                    % (*m, left.mean(), left.std(ddof=1))
                    if real
                    else ''
                )
                + ' | the simulated surveys themselves %+.4f ± %.4f | the answer to a stretch across the sky is %.2f of that along the line of sight | %d fast mocks, %d stretched'
                % (raw.mean(), raw.std(ddof=1) / len(raw) ** 0.5, same, len(F) // 2, len(T)),
                flush=True,
            )
    tot = 0
    for p, (name, _, _) in enumerate(PAIRS):
        W, s = average(SAMPLES, [rows[n, p][1] for n in SAMPLES], [rows[n, p][2] for n in SAMPLES])
        y = np.array([rows[n, p][0] for n in SAMPLES])
        x2 = ((y / [rows[n, p][1] for n in SAMPLES]) ** 2).sum()
        tot += x2
        k = len(SAMPLES)
        print(
            'all %s, %s: %s± %.4f' % ('eight' if k == 8 else k, name, '%+.4f ' % (W @ y) if real else '', s)
            + (
                ', chi2 %.1f for %d (chance %.2f); without the simulations as a guide %+.4f'
                % (x2, k, chance(x2, k), W @ [rows[n, p][3] for n in SAMPLES])
                if real
                else ''
            )
        )
    if real:
        print('all %d numbers: chi2 %.1f (chance %.2f)' % (2 * k, tot, chance(tot, 2 * k)))


if __name__ == '__main__':
    what, a, folder = sys.argv[1], sys.argv[2:], sys.argv[-1]
    if what == 'small':
        small(folder)
    if what == 'map':
        om, which, i, n, work = a[:5]
        os.environ['ONLY'] = n
        if om in STRETCHED:
            stretched(om, n)
        if om == 'few':
            few(which, int(i))
        sys.exit(job.main(which, int(i), work + '/om%s_%s' % (om, n), folder, False) > 0)
    if what == 'sky':
        sky(a[0], int(a[1]), a[2], folder)
    if what == 'pole':
        pole(a[0], int(a[1]), a[2], a[3], folder)
    if what == 'answers':
        answers(folder)
    if what in ('expect', 'real'):
        maps(folder, what == 'real')
        print()
        null(folder, what == 'real')
