"""From what we measure around the voids to numbers about the universe.

    python cosmology.py bias /data        how much more the galaxies cluster than those of the simulations. From the correlation function of all galaxies (fields.py)   -> /data/cosmology/bias.npz
    python cosmology.py results /data     after growth.py real and cross.py real: growth, geometry, lensing and gravity, sample by sample and together                  -> /data/cosmology/results.npz
    python cosmology.py choices /data     the averages for every other way to read the voids (growth.CHOICES)

Growth: growth.py gives b, the motions of the galaxies over their clustering, in units of the simulation's: b = beta / beta(simulation). The growth of structure is f sigma8 = beta times the clustering of the
galaxies, so f sigma8 = b * f sigma8 (simulation) * clustering (real) / clustering (simulation).
Geometry: F_AP = D_M / D_H = (1 + e) times that of the assumed universe.
Gravity: light and galaxies feel different sides of gravity. In Einstein's theory the lensing by a void and the stream of galaxies out of it belong together. The ratio of both, each in units of the simulation's, is 1 if
Einstein is right: G = A / (b * c), with A the lensing around the voids (cross.py), and c how much emptier of galaxies our voids are than the simulation's, seen through the same filter (parts.py). G times matter density / growth
rate is what others call E_G."""

import sys
import os
import glob
import numpy as np
import surveys
import truth
import skymaps
import growth
from surveys import CAPS, OM
from scipy.integrate import quad, trapezoid

S8 = 0.8080
SAMPLES = growth.SAMPLES
R = slice(3, 13)  # sigma8 of AbacusSummit. The correlation function between 15 and 65 Mpc/h
DENSE = (
    'SDSS',
    'BGS20',
)  # the two dense samples nearby. The first results left them out of the averages, because their mocks clustered too weakly. Both averages are printed
D = lambda z: skymaps.growth(z) / skymaps.growth(0)
rate = skymaps.rate
aH = lambda z: skymaps.E(z) / (1 + z)


def fs8(z, om=OM):
    return rate(z) * S8 * D(z)


OUTPUTS = dict(
    c000=dict(BGS20=0.2, BOSS1=0.4, BOSS2=0.65),
    r00={
        'SDSS': 0.1,
        'BGS20': 0.2,
        'BGS': 0.3,
        'BOSS1': 0.4,
        'BOSS2': 0.65,
        'LRG1': 0.5,
        'LRG2': 0.725,
        'LRG+ELG': 0.95,
    },
)  # of our own surveys (universes.py, recipes.py)


def snapshot(n, z):
    o = OUTPUTS.get(growth.ruler(n))
    return (
        np.full(len(z), o[n]) if o else np.array([0.2, 0.5, 0.8])[truth.output(n, z)]
    )  # the simulation output that the mock's galaxies at this redshift come from


def simulated(n, z):
    """f sigma8 as the mock's galaxies show it: their speeds are those of the simulation output, seen at another redshift"""
    s = snapshot(n, z)
    return fs8(s) * aH(s) / aH(z)


def kaiser(b):
    return 1 + 2 * b / 3 + b * b / 5


def matter(r, z):
    k = np.geomspace(1e-4, 20, 20000)
    p = skymaps.linear(k) * k**3 / 2 / np.pi**2 * np.exp(-((k * 0.5) ** 2))
    return D(z) ** 2 * np.array([trapezoid(p * np.sinc(k * q / np.pi), np.log(k)) for q in r])


def voids_z(folder, n):
    from astropy.table import Table

    z = [
        np.asarray(t['z'])[np.asarray(t['clear'])]
        for t in (Table.read(folder + '/catalogs/%s_%s_small.fits' % (n, c)) for c in CAPS)
        if len(t)
    ]
    return np.concatenate(z)


def bias(folder):
    """for each sample: clustering of the real galaxies over that of the simulation's, both without the effect of the motions, and the simulation's bias and beta"""
    out = {}
    r = np.arange(150 / 5) * 5 + 2.5
    rd = lambda w: [
        dict(np.load(f)) for f in sorted(glob.glob(folder + '/fields/%s/*.npz' % w)) if '.tmp' not in f
    ]
    Q = {w: rd(w) for w in ('real', 'abacus', 'thin', 'c000', 'r00', 'ez', 'patchy')}
    xi = (
        lambda q, n: sum(q['%s_%s_pairs00' % (n, c)] for c in CAPS if '%s_%s_pairs00' % (n, c) in q)[R]
        / sum(q['%s_%s_expected00' % (n, c)] for c in CAPS if '%s_%s_expected00' % (n, c) in q)[R]
    )
    for n in SAMPLES:
        base = growth.ruler(n)
        fast = 'patchy' if n.startswith('BOSS') else 'abacus' if n in ('SDSS', 'BGS20') else 'ez'
        x = xi(Q['real'][0], n)
        S, F = (
            np.array([xi(q, n) for q in Q[w] if any(k.startswith(n + '_') for k in q)]) for w in (base, fast)
        )
        m = S.mean(0)
        C = np.cov(F.T)
        d = np.sqrt(np.diag(C))
        C = np.linalg.inv((0.8 * C / np.outer(d, d) + 0.2 * np.eye(len(d))) * np.outer(d, d))
        fit = lambda y, t: (y @ C @ t) / (t @ C @ t)
        a = fit(x, m)
        sa = np.std([fit(y, F.mean(0)) for y in F], ddof=1) * (1 + 1 / len(S)) ** 0.5
        z = voids_z(folder, n)
        zs = snapshot(n, z).mean()
        am = fit(m, matter(r[R], zs))
        f = simulated(n, z).mean() / S8 / D(zs)[0]
        bs = am**0.5
        for _ in range(50):
            bs = (am / kaiser(f / bs)) ** 0.5
        out[n] = (z.mean(), a, sa, bs, f / bs, simulated(n, z).mean(), fs8(z).mean())
        print(
            '%-8s z = %.3f | clustering (power) over the simulation %.3f ± %.3f, by distance %s | bias of the simulation %.2f, beta %.3f | f sigma8: simulation %.4f, standard model at this redshift %.4f | %d simulations, %d fast mocks'
            % (
                n,
                z.mean(),
                a,
                sa,
                ' '.join('%.2f' % q for q in x / m),
                bs,
                f / bs,
                out[n][5],
                out[n][6],
                len(S),
                len(F),
            )
        )
    os.makedirs(folder + '/cosmology', exist_ok=True)
    np.savez(folder + '/cosmology/bias.npz', **{k: np.array(v) for k, v in out.items()})


# samples that see a part of the same space, so that their results are not independent
SHARED = {
    ('SDSS', 'BGS20'),
    ('BGS20', 'BGS'),
    ('BGS20', 'BOSS1'),
    ('BGS', 'BOSS1'),
    ('BOSS1', 'LRG1'),
    ('BOSS2', 'LRG1'),
    ('BOSS2', 'LRG2'),
}


def together(names, err, sims, j, H=None):
    """covariance of one number (j) of several samples: the errors, with the correlation that the same simulations show where two samples share space. H: what each pair of recipes for the galaxies does to the samples. It is a part of
    err, and if a recipe is wrong, it is wrong for all samples at once"""
    err = np.asarray(err) if H is None else np.sqrt(np.asarray(err) ** 2 - (H**2).sum(0))
    C = np.diag(err**2)
    for a in range(len(names)):
        for b in range(a):
            if (names[a], names[b]) in SHARED or (names[b], names[a]) in SHARED:
                r = max(np.corrcoef(sims[a][:, j], sims[b][:, j])[0, 1], 0)
                C[a, b] = C[b, a] = min(r, 0.9) * err[a] * err[b]
    return C if H is None else C + H.T @ H


def common(size, rho=1.0, shared=0.0):
    """covariance of an error of this size in each sample, that goes together by rho, and of a second one (shared) that is the same in all samples"""
    s = np.asarray(size)
    t = np.zeros(len(s)) + shared
    return np.outer(s, s) * rho + np.diag(s**2) * (1 - rho) + np.outer(t, t)


def elsewhere(folder, names):
    """the error for other universes than the simulated one (others.py): for growth and for the stretch, the size in each sample, how far they go together, and what the test set asks for on top, the same in all samples. SDSS, not among the
    tests, gets the size of BGS20"""
    f = folder + '/growth/universes.npz'
    if not os.path.exists(f):
        return [(np.zeros(len(names)), 1.0, 0.0)] * 2
    U = np.load(f)
    n = [str(x) for x in U['names']]
    return [
        (
            np.array([U[k][n.index('BGS20' if x == 'SDSS' else x)] for x in names]),
            float(U[k][-1]),
            float(U[k + '_shared']) if k + '_shared' in U.files else 0.0,
        )
        for k in ('growth', 'stretch')
    ]


def average(x, C):
    W = np.linalg.solve(C, np.ones(len(x)))
    m = (W * x).sum() / W.sum()
    d = np.asarray(x) - m
    return m, W.sum() ** -0.5, d @ np.linalg.solve(C, d)


def om_of(e, z):
    """the matter density of a flat universe whose F_AP at z is 1 + e times that of the assumed one"""
    o = np.linspace(0.01, 0.99, 197)
    return np.interp(e, [growth.F_AP(z, q) / growth.F_AP(z) - 1 for q in o], o)


def index(z, gamma):
    """f sigma8 if structure grows as (matter density at z)^gamma, with the same amplitude as in the standard model when it all began"""
    a = np.linspace(-np.log(51), 0, 4001)
    om = lambda x: OM * np.exp(-3 * x) / (OM * np.exp(-3 * x) + 1 - OM)
    f = om(a) ** gamma
    g = om(a) ** 0.55
    s = np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(a))]
    t = np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(a))]
    x = -np.log(1 + z)
    return np.interp(x, a, f) * S8 * D(z) * np.exp(np.interp(x, a, s) - np.interp(x, a, t))


def results(folder, choice='main', save=True):
    G, B = np.load(folder + '/growth/real.npz'), np.load(folder + '/cosmology/bias.npz')
    names = [n for n in SAMPLES if '%s|%s|fit' % (n, choice) in G.files]
    T = {}
    out = {}
    (ug, rg, cg), (ue, re, ce) = elsewhere(folder, names)
    ag, ae = np.hypot(ug, cg), np.hypot(ue, ce)  # ag, ae: with what the test set asks for
    for n in names:
        k = '%s|%s|' % (n, choice)
        p, s = G[k + 'fit'], G[k + 'error']
        z, c, sc, bs, beta, sim, std = B[n]
        f = lambda b, c=c: b * sim * np.sqrt(c * kaiser(beta) / kaiser(b * beta))
        sf = np.hypot((f(p[0] + s[0]) - f(p[0] - s[0])) / 2, f(p[0]) * sc / c / 2)
        x, m = G[k + 'x'], G[k + 'mean']
        q = np.r_[0:8, 16:24][np.r_[1:6, 9:14]]
        q = q[q < len(x)]
        v = G[k + 'std'][q]
        empty = (x[q] * m[q] / v**2).sum() / (m[q] ** 2 / v**2).sum()
        h = G[k + 'halos'] if k + 'halos' in G.files else np.zeros((0, len(p)))
        T[n] = dict(
            hb=h[:, 0],
            he=h[:, 1],
            hf=h[:, 0] * (f(p[0] + s[0]) - f(p[0] - s[0])) / 2 / s[0] / std,
            z=z,
            b=p[0],
            sb=s[0],
            e=p[1],
            se=s[1],
            f=f(p[0]),
            sf=sf,
            std=std,
            F=growth.F_AP(z) * (1 + p[1]),
            sF=growth.F_AP(z) * np.hypot(s[1], ae[names.index(n)]),
            c=empty,
            sims=G[k + 'sims'],
            chance=(f(p[0] + (d := G[k + 'scatter'][:, :2].std(0, ddof=1))[0]) - f(p[0] - d[0])) / 2 / std,
            wide=d[1],
        )
        V = (
            G[k + 'parts'][:4, :2] * ((f(p[0] + s[0]) - f(p[0] - s[0])) / 2 / s[0] / std, 1)
            if k + 'parts' in G.files
            else np.zeros((4, 2))
        )
        T[n]['parts'] = np.vstack([V, (f(p[0]) * sc / c / 2 / std, 0)])
        tf, te = np.hypot(sf, ag[names.index(n)] * std), np.hypot(
            s[1], ae[names.index(n)]
        )  # tf, te: with the error for other universes. parts: chance, random speeds, the noise of our surveys, that of the correction for what they lack (growth.py), clustering
        T[n]['errors'] = tf, te, T[n]['chance'] * std, d[1]
        print(
            '%-8s z = %.2f | b %.3f ± %.3f | f sigma8 %.3f ± %.3f, standard model %.3f (%+.1f sigma) | stretch %+.4f ± %.4f, F_AP %.4f ± %.4f, standard model %.4f (%+.1f sigma) | matter density from it %.2f, %.2f to %.2f | contrast of the galaxies around the voids %.3f of the simulation'
            % (
                n,
                z,
                p[0],
                s[0],
                T[n]['f'],
                tf,
                std,
                (T[n]['f'] - std) / tf,
                p[1],
                te,
                T[n]['F'],
                T[n]['sF'],
                growth.F_AP(z),
                p[1] / te,
                om_of(p[1], z),
                om_of(p[1] - te, z),
                om_of(p[1] + te, z),
                empty,
            )
        )
    A = np.array(
        [[T[n][k] for k in ('z', 'b', 'sb', 'e', 'se', 'f', 'sf', 'std', 'F', 'sF', 'c')] for n in names]
    )
    sims = [T[n]['sims'] for n in names]
    Hb, He, Hf = (np.array([T[n][k] for n in names]).T for k in ('hb', 'he', 'hf'))
    for tag, use in (
        ('main', names),
        ('six', [n for n in names if n not in DENSE]),
        ('DESI', [n for n in names if n[:3] in ('BGS', 'LRG')]),
        ('DESI, four', [n for n in names if n[:3] in ('BGS', 'LRG') and n not in DENSE]),
        ('BOSS', [n for n in names if n.startswith('BOSS')]),
    ):
        i = [names.index(n) for n in use]
        y = A[i]
        C = together(use, y[:, 6] / y[:, 7], [sims[a] for a in i], 0, Hf[:, i]) + common(ug[i], rg, cg)
        m, s, x2 = average(y[:, 5] / y[:, 7], C)
        Ce = together(use, y[:, 4], [sims[a] for a in i], 1, He[:, i]) + common(ue[i], re, ce)
        me, se, x2e = average(y[:, 3], Ce)
        o = np.linspace(0.05, 0.9, 171)
        chi = np.array(
            [
                (lambda d: d @ np.linalg.solve(Ce, d))(
                    y[:, 3] - np.array([growth.F_AP(z, q) / growth.F_AP(z) - 1 for z in y[:, 0]])
                )
                for q in o
            ]
        )
        best = o[chi.argmin()]
        ok = o[chi < chi.min() + 1]
        C8 = C * np.outer(y[:, 7], y[:, 7])
        g = np.linspace(0, 1.5, 301)
        xg = np.array(
            [
                (lambda d: d @ np.linalg.solve(C8, d))(
                    y[:, 5] - np.array([float(np.ravel(index(z, q))[0]) for z in y[:, 0]])
                )
                for q in g
            ]
        )
        kg = g[xg < xg.min() + 1]
        F = np.array([G['%s|%s|fast' % (n, choice)] for n in use])
        Wb, We = (np.linalg.solve(c, np.ones(len(use))) for c in (C, Ce))
        fast = ((Wb * F[:, 0]).sum() - (Wb * y[:, 1]).sum()) / Wb.sum(), (
            (We * F[:, 1]).sum() - (We * y[:, 3]).sum()
        ) / We.sum()
        wb, we = Wb / Wb.sum(), We / We.sum()
        only = lambda k, w, j: (w @ together(use, [T[n][k] for n in use], [sims[a] for a in i], j) @ w) ** 0.5
        open_ = (
            ((Hf[:, i] @ wb) ** 2).sum() ** 0.5,
            ((He[:, i] @ we) ** 2).sum() ** 0.5,
            (wb @ common(ug[i], rg) @ wb) ** 0.5,
            (we @ common(ue[i], re) @ we) ** 0.5,
            only('chance', wb, 0),
            only('wide', we, 1),
        )  # how far the averages move if the fast mocks say what to expect. And the parts of the errors that come from the recipes, from other universes, and from chance
        print(
            '%-12s f sigma8 over the standard model %.3f ± %.3f (chi2 %.1f for %d) | stretch %+.4f ± %.4f (chi2 %.1f for %d) | matter density %.3f, %.3f to %.3f | growth index %.2f, %.2f to %.2f (Einstein 0.55) | with the fast mocks as the guide: motions %+.3f, stretch %+.4f | of the errors, the recipes ± %.3f and ± %.4f, other universes ± %.3f and ± %.4f, chance ± %.3f and ± %.4f'
            % (
                tag,
                m,
                s,
                x2,
                len(use) - 1,
                me,
                se,
                x2e,
                len(use) - 1,
                best,
                ok[0],
                ok[-1],
                g[xg.argmin()],
                kg[0],
                kg[-1],
                *fast,
                *open_,
            )
        )
        out[tag] = np.array(
            [m, s, x2, me, se, x2e, best, ok[0], ok[-1], g[xg.argmin()], kg[0], kg[-1], *fast, *open_]
        )
        Q = out[tag + '|parts'] = np.array(
            [
                [
                    (w @ together(use, [T[n]['parts'][a, j] for n in use], [sims[b] for b in i], j) @ w)
                    ** 0.5
                    for j, w in ((0, wb), (1, we))
                ]
                for a in range(5)
            ]
            + [open_[:2], open_[2:4], (cg, ce)]
        )
        print(
            '             the errors in parts: '
            + ', '.join(
                '%s %.3f and %.4f' % (a, *b)
                for a, b in zip(
                    (
                        'chance',
                        'random speeds',
                        'our surveys',
                        'what they lack',
                        'clustering',
                        'recipes',
                        'other universes',
                        'added after the test set',
                    ),
                    Q,
                )
            )
        )
    f = surveys.usual(folder) + '/cross/real_kappa.npz'
    h = surveys.usual(folder) + '/cross/parts_show.npz'
    if os.path.exists(f) and os.path.exists(h):
        L, P = np.load(f), np.load(h)
        use = names
        print('\nGravity: G = lensing / (motions x galaxies around the voids), 1 in Einstein\'s theory')
        a = np.array([L[n][0] for n in use])
        i = [growth.SAMPLES.index(n) for n in use]
        CA = L['covariance'][np.ix_(i, i)]
        b, sb = (np.array([T[n][k] for n in use]) for k in ('b', 'sb'))
        c, sc = (np.array([P[n][k] for n in use]) for k in (4, 5))
        x = b * c
        Cb = together(use, (sb**2 - (Hb**2).sum(0)) ** 0.5, [T[n]['sims'] for n in use], 0)
        Cx = Cb * np.outer(c, c) + np.diag((b * sc) ** 2) + common(ug * x, rg, cg * x)
        Hx = Hb * c
        HA = (
            L['halos'][:, i] if 'halos' in L.files and len(Hb) else 0 * Hx
        )  # the same recipe moves the lensing and the motions

        def fit(k):
            """the ratio of two numbers that both have errors"""
            g = np.linspace(-1, 4, 5001)
            X = np.array(
                [
                    (
                        lambda d, h: d
                        @ np.linalg.solve(CA[np.ix_(k, k)] + q * q * Cx[np.ix_(k, k)] + h.T @ h, d)
                    )(a[k] - q * x[k], HA[:, k] - q * Hx[:, k])
                    for q in g
                ]
            )
            ok = g[X < X.min() + 1]
            return g[X.argmin()], ok[0], ok[-1], X.min()

        for j, n in enumerate(use):
            q = fit([j])
            out['G_' + n] = np.array([*q, a[j], CA[j, j] ** 0.5, b[j], sb[j], c[j], sc[j]])
            print(
                '%-8s lensing %.2f ± %.2f | motions %.2f ± %.2f | galaxies around the voids %.3f ± %.3f | G %.2f, %.2f to %.2f'
                % (n, *out['G_' + n][4:], *q[:3])
            )
        for tag, k in (
            ('all', range(len(use))),
            ('six', [j for j, n in enumerate(use) if n not in DENSE]),
            ('DESI', [j for j, n in enumerate(use) if n[:3] in ('BGS', 'LRG')]),
            ('DESI, four', [j for j, n in enumerate(use) if n[:3] in ('BGS', 'LRG') and n not in DENSE]),
            ('BOSS', [j for j, n in enumerate(use) if n.startswith('BOSS')]),
        ):
            k = list(k)
            q = fit(k)
            out['G_' + tag] = np.array(q)
            z = np.average([T[use[j]]['z'] for j in k], weights=x[k] ** 2 / np.diag(CA)[k])
            print(
                '%-8s G %.2f, %.2f to %.2f (chi2 %.1f for %d) | as E_G at z = %.2f: %.3f, %.3f to %.3f, standard model %.3f'
                % (tag, *q, len(k) - 1, z, *(np.array(q[:3]) * OM / rate(z)), OM / rate(z))
            )
    if save:
        np.savez(
            folder + '/cosmology/results.npz',
            names=np.array(names),
            table=A,
            errors=np.array([T[n]['errors'] for n in names]),
            **out,
        )
    return out


def choices(folder):
    import io
    import contextlib

    for c in growth.CHOICES:
        with contextlib.redirect_stdout(io.StringIO()):
            o = results(folder, c, False)
        print(
            '%-15s ' % c
            + ' | '.join(
                '%s: growth %.2f ± %.2f, stretch %+.1f%% ± %.1f%%, gravity %.2f (%.2f to %.2f)'
                % (t, *o[t][[0, 1]], *(100 * o[t][[3, 4]]), *o['G_' + ('all' if t == 'main' else t)][:3])
                for t in ('main', 'DESI', 'BOSS')
            ),
            flush=True,
        )


if __name__ == '__main__':
    if sys.argv[1] == 'bias':
        bias(sys.argv[2])
    if sys.argv[1] == 'results':
        results(sys.argv[-1], *sys.argv[2:-1])
    if sys.argv[1] == 'choices':
        choices(sys.argv[2])
