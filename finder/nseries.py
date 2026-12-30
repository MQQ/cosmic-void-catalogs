"""Part 4 of the test set (docs/test-set.md): surveys that others have made, with another simulation code, in another universe, and with other galaxies. The 84 N-series mocks of the BOSS team show the northern sky at z = 0.43 to 0.7. We treat them like
a real survey: our own surveys with their sky, their density and their clustering say what to expect, and the final method reads growth and stretch from them. This is done once, after the method is frozen. Everything lies in a folder of its own.

    python nseries.py fetch <texts> /data/nseries                    the official text files as our small ones, their sky, and how dense their galaxies are
    python nseries.py own r00-r14 3 /data/nseries                    our own surveys for them: what four observers see in phase 3 (recipes.py make; tune: recipes.py tune; aim 1.02: recipes.py aim)
    python nseries.py voids ns 17 <work> /data/nseries               the voids of one survey: ns, patchy (BOSS's fast mocks on the same sky), r00, r00-slow, r07 ...
    python nseries.py map tall r00 12 <work> /data/nseries           the same in a stretched map (ap_checks.py)
    python nseries.py fields ns 17 <work> /data/nseries              how strongly the galaxies cluster (fields.py)
    python nseries.py compare /data/nseries                          ... over those of our own surveys: the factor for aim
    python nseries.py forecast /data/nseries                         the errors, from our own and the fast mocks alone
    python nseries.py read /data/nseries                             once: the readings of the 84 surveys        -> growth/nseries.npz
    python nseries.py judge /data/nseries                            rule 6 of the test set

The map is flat (FLAT=64) as in the final method. The N-series universe: flat, matter density 0.286, sigma8 0.82, h 0.7, baryons 0.047, tilt 0.96. All galaxies come from one output at z = 0.5, and their motions are drawn as at z = 0.5 everywhere.
"""

import os
import sys
import glob
import numpy as np
import surveys

surveys.CAPS = ('NGC',)
NAME, KEY, Z = 'BOSSN', ('BOSSN', '0.500'), (0.43, 0.70)
surveys.REACH[NAME] = Z
surveys.SLICES[NAME] = (
    [NAME],
    *Z,
)  # before the others copy CAPS. The name begins with BOSS, so growth.py treats it as it treats BOSS
import mocks
import recipes
import job
import fields
import growth
import cosmology
import skymaps
import universes

recipes.TRACERS[KEY] = dict(
    z=Z, density=5.5e-4, least=1e12, scatter=0.25, first=1.1, more=12.0, slope=1.0, middle=0.25, speed=0.9
)
recipes.SEEN[NAME] = Z  # the recipe of BOSS
job.SETS.update({w: (NAME,) for w in ('ns', 'patchy', *('r%02d' % i for i in range(15)))})
os.environ['ONLY'] = NAME
TRUE = dict(om=0.286, h=0.7, ob=0.047, ns=0.96, s8=0.82)
AT = 0.5
N = 84
AS = os.environ.get('AS', 'ns')
PLAY = (
    '' if AS == 'ns' else '_' + AS
)  # AS=patchy: a rehearsal of read and judge, with 84 of BOSS's fast mocks in the place of the N-series

SMALL = mocks.small


def small(which, i, work, folder, only=None):
    """the small files of one survey, as mocks.small makes them for all others"""
    none = np.zeros(surveys.NPIX, 'u1')
    if which == 'ns':
        return surveys.save(
            work,
            NAME,
            [list(np.load(folder + '/galaxies/%04d.npy' % i).astype('f8'))],
            [np.load(folder + '/small/%s_NGC.npz' % NAME)['place'].astype('f8')],
            none,
        )
    if which == 'patchy':
        up = os.path.dirname(folder.rstrip('/'))
        s = np.load(up + '/mocks/skies/patchy_BOSS.npz')
        E = surveys.EDGES
        e = np.clip(E, *surveys.dist(np.array(Z)))
        inside = (e[1:] ** 3 - e[:-1] ** 3) / (E[1:] ** 3 - E[:-1] ** 3)
        return surveys.save(
            work,
            NAME,
            [list(mocks.galaxies_of('patchy', i, 'BOSS', up)[0])],
            [s['place'][0].astype('f8')],
            s['region'],
            s['drawn'][:1] * inside,
        )
    b, v = mocks.split(which)
    g, m, _ = recipes.survey(b, i, folder, NAME, v)
    surveys.save(work, NAME, mocks.weaken(which, i, g[:1]), m, none)


mocks.small = small
REDSHIFT = growth.Sample.redshift
growth.Sample.redshift = lambda s, which, i: REDSHIFT(s, 'r00', 0)


def fetch(raw, folder):
    """galaxies: right ascension, declination, redshift, weight 1 (the mocks lost galaxies where the survey was not complete, and so did their random points)"""
    os.makedirs(folder + '/galaxies', exist_ok=True)
    n = []
    some = []
    for i in range(1, N + 1):
        f = folder + '/galaxies/%04d.npy' % i
        x = np.load(f) if os.path.exists(f) else np.loadtxt(raw + '/CutskyN%d.rdzw' % i, usecols=(0, 1, 2)).T
        g = np.stack([*x[:3], np.ones(x.shape[1])]).astype('f4')
        np.save(f, g)
        n.append(g.shape[1])
        some.append(g[:, i % N :: N])
    r = np.loadtxt(raw + '/Nseries_cutsky_randoms_50x_redshifts.dat', usecols=(0, 1, 4)).T
    place = surveys.weigh(r[0], r[1]).astype('f8')
    full = surveys.weigh(r[0], r[1], r[2]) / np.maximum(place, 1)
    g = np.load(folder + '/galaxies/0001.npy')
    px = surveys.pixel(g[0].astype('f8'), g[1].astype('f8'))
    d = surveys.weigh(g[0].astype('f8'), g[1].astype('f8'))
    for a, b in ((0.7, 0.9), (0.9, 0.97), (0.97, 0.995), (0.995, 1.01)):
        k = (full >= a) & (full < b) & (place > 0)
        print(
            'places with completeness %.3f to %.3f: %.5f galaxies per random point'
            % (a, b, d[k].sum() / max(place[k].sum(), 1)),
            flush=True,
        )
    print(
        '%d surveys with %.0f galaxies (scatter %.0f), %d random points, %.0f deg2'
        % (len(n), np.mean(n), np.std(n), r.shape[1], (place > 0).mean() * 41253),
        flush=True,
    )
    surveys.save(
        folder, NAME, [list(np.concatenate(some, 1).astype('f8'))], [place], np.zeros(surveys.NPIX, 'u1')
    )
    q = dict(np.load(folder + '/small/%s_NGC.npz' % NAME))
    np.savez(
        folder + '/small/%s_SGC.npz' % NAME, **{**q, 'g': q['g'][:, :0], 'place': 0 * q['place']}
    )  # nothing in the south. recipes.py wants a file
    z = q['g'][2].astype('f8')
    e = np.linspace(*Z, 28)
    v = (
        np.diff(surveys.dist(e) ** 3)
        / 3
        * (place / np.median(place[place > 0])).sum()
        * 4
        * np.pi
        / surveys.NPIX
    )
    print(
        'galaxies per (Mpc/h)^3 / 1e-4 by redshift: '
        + ' '.join('%.2f' % (1e4 * x) for x in np.histogram(z, e)[0] / v),
        flush=True,
    )


def weights(F):
    """how cosmology.py weighs the distances from 15 to 65 Mpc/h, from the scatter of the surveys F"""
    C = np.cov(F.T)
    d = np.sqrt(np.diag(C))
    C = np.linalg.inv((0.8 * C / np.outer(d, d) + 0.2 * np.eye(len(d))) * np.outer(d, d))
    return lambda y, t: (y @ C @ t) / (t @ C @ t)


def xi(folder, which):
    return np.array(
        [
            (q[NAME + '_NGC_pairs00'] / q[NAME + '_NGC_expected00'])[cosmology.R]
            for f in sorted(glob.glob(folder + '/fields/%s/*.npz' % which))
            if '.tmp' not in f
            for q in [np.load(f)]
        ]
    )


def compare(folder):
    """clustering (power) of these galaxies over that of our own surveys, and its error: of the mean of all 84, against the mean of ours"""
    F, S = xi(folder, 'ns'), xi(folder, 'r00')
    fit = weights(F)
    m = S.mean(0)
    a = fit(F.mean(0), m)
    s = np.hypot(
        np.std([fit(y, m) for y in F], ddof=1) / len(F) ** 0.5,
        np.std([fit(y, m) for y in S], ddof=1) / len(S) ** 0.5,
    )
    r = np.arange(150 / 5) * 5 + 2.5
    am = fit(m, cosmology.matter(r[cosmology.R], np.array([AT])))
    f = skymaps.rate(AT)
    b = am**0.5
    for _ in range(50):
        b = (am / cosmology.kaiser(f / b)) ** 0.5
    print(
        'the N-series galaxies cluster %.4f ± %.4f times as strongly (power) as ours, by distance %s | %d and %d surveys | bias of ours %.2f, beta %.3f'
        % (a, s, ' '.join('%.2f' % q for q in F.mean(0) / m), len(F), len(S), b, f / b),
        flush=True,
    )
    return a, s, f / b


def linear(k, om, h, ob, ns, s8):
    """the matter's power spectrum today, as in skymaps.py, for any flat universe"""
    old = skymaps.OM
    skymaps.OM = om
    try:
        return skymaps.linear(k, h, ob, ns, s8)
    finally:
        skymaps.OM = old


def growing(om):
    """growth factor at z = 0.5 over that today"""
    a = np.linspace(np.log(1 / (1 + AT)), 0, 2001)
    f = rate(np.exp(-a) - 1, om)
    return float(np.exp(-((f[1:] + f[:-1]) / 2 * np.diff(a)).sum()))


def rate(z, om):
    return (om * (1 + z) ** 3 / (om * (1 + z) ** 3 + 1 - om)) ** 0.55


def truth(z, folder):
    """growth over that of the assumed universe as our own surveys show it, and the stretch. Growth means growth rate times clustering of the matter, whose strength is compared like that of the galaxies: by its correlation function in our map at 15 to 65 Mpc/h, with
    the same weights. (The two universes differ in shape as well as in strength, so it matters which scales are compared.)
    """
    r = (np.arange(150 / 5) * 5 + 2.5)[cosmology.R]
    k = np.geomspace(1e-4, 20, 20000)
    us = dict(om=surveys.OM, h=0.6736, ob=0.0493, ns=0.9649, s8=cosmology.S8)
    v = lambda om: (universes.distance(z, om, -1.0, 0.0) ** 2 / universes.E(z, om, -1.0, 0.0)) ** (1 / 3)

    def matter(q, r):
        p = linear(k, **q) * growing(q['om']) ** 2 * k**3 / 2 / np.pi**2 * np.exp(-((k * 0.5) ** 2))
        return np.array([cosmology.trapezoid(p * np.sinc(k * x / np.pi), np.log(k)) for x in r])

    ratio = weights(xi(folder, 'ns'))(matter(TRUE, r * v(TRUE['om']) / v(us['om'])), matter(us, r))
    aH = lambda x: growth.E(x, surveys.OM) / (1 + x)
    return (
        rate(AT, TRUE['om']) / rate(AT, us['om']) * ratio**0.5 / (aH(AT) / aH(z)),
        universes.ratio(z, TRUE['om'], -1.0, 0.0) / universes.ratio(z, surveys.OM, -1.0, 0.0) - 1,
    )


def parts(r, f):
    """the errors of b and e: of one survey by chance, and what all surveys share: the random speeds, the noise of what we expect, the recipes"""
    D = {}
    [D.setdefault(i // 10, []).append(r(x)[0]) for i, x in r.new.items()]
    D = np.array([np.mean(d, 0) for d in D.values()])
    speeds = sum(
        ((r.R - np.eye(len(r.R)))[:, j] ** 2 / r.limit[j] for j in np.flatnonzero(r.limit)),
        np.zeros(len(r.R)),
    )
    return (
        f[:, :2].std(0, ddof=1),
        speeds[:2] ** 0.5,
        D.std(0, ddof=1)[:2] / len(D) ** 0.5,
        (r.shifts() ** 2).sum(0)[:2] ** 0.5,
    )


def read(folder):
    home = surveys.home(folder)
    S = growth.Sample(NAME, home)
    r = growth.Reader(S, {})
    f = r.scatter()
    p = np.array([r(growth.vector(growth.grab((AS, i, NAME, home)), r.q))[0] for i in range(1, N + 1)])
    os.makedirs(home + '/growth', exist_ok=True)
    c = compare(folder)
    e = parts(r, f)
    np.savez(
        home + '/growth/nseries%s.npz' % PLAY,
        read=p,
        parts=np.array(e),
        z=S.z,
        clustering=np.array(c),
        expected=r.ref,
    )
    print(
        'z = %.3f, %d surveys: ' % (S.z, len(p))
        + growth.line(r.names, p.mean(0), p.std(0, ddof=1) / len(p) ** 0.5)
        + ' | scatter of one %.3f and %.4f, the fast mocks say %.3f and %.4f'
        % (*p[:, :2].std(0, ddof=1), *e[0]),
        flush=True,
    )


def judge(folder, main='/data/flat64'):
    home = surveys.home(folder)
    q = np.load(home + '/growth/nseries%s.npz' % PLAY)
    a, sa, beta = q['clustering']
    g = lambda b: b * np.sqrt(a * cosmology.kaiser(beta) / cosmology.kaiser(b * beta))
    G = g(q['read'][:, 0])
    e = q['read'][:, 1]
    up = (g(1.001) - g(0.999)) / 0.002
    t = truth(float(q['z']), folder)
    U = np.load(main + '/growth/universes.npz')
    j = [str(x) for x in U['names']].index('BOSS2')
    for k, x, y, s, c in (('growth', G, t[0], up, sa / a / 2), ('stretch', e, t[1], 1.0, 0.0)):
        i = ('growth', 'stretch').index(k)
        P = q['parts'][:, i] * s
        chance = x.std(ddof=1) / len(x) ** 0.5
        other = U[k][j]
        tot = (chance**2 + (P[1:] ** 2).sum() + c**2 + other**2) ** 0.5
        d = x.mean() - y
        print(
            'RULE 6, %s: found %+.4f, true %+.4f, miss %+.4f ± %.4f (chance %.4f, random speeds %.4f, what we expect %.4f, recipes %.4f, clustering %.4f, other universes as in BOSS2 %.4f): %s | without a correction the assumed universe would miss by %+.4f'
            % (
                k,
                x.mean(),
                y,
                d,
                tot,
                chance,
                *P[1:],
                c,
                other,
                'passed' if abs(d) <= 2 * tot else 'FAILED',
                (1.0 if i == 0 else 0.0) - y,
            )
        )


if __name__ == '__main__':
    what, a, folder = sys.argv[1], sys.argv[2:], sys.argv[-1]
    if what == 'fetch':
        fetch(a[0], folder)
    if what == 'own':
        recipes.make(a[0], int(a[1]), folder)
    if what == 'tune':
        recipes.tune(a[0], folder)
    if what == 'aim':
        recipes.aim(*KEY, float(a[0]))
    if what == 'voids':
        sys.exit(job.main(a[0], int(a[1]), a[2], folder, False) > 0)
    if what == 'map':
        import ap_checks

        ap_checks.stretched(a[0], NAME)
        sys.exit(job.main(a[1], int(a[2]), a[3] + '/' + a[0], folder, False) > 0)
    if what == 'fields':
        fields.main(a[0], int(a[1]), a[2], folder)
    if what == 'compare':
        compare(folder)
    if what == 'forecast':
        S = growth.Sample(NAME, surveys.home(folder))
        growth.forecast(S)
        growth.test(S)
        print('what should be found: growth %.4f, stretch %+.4f' % truth(S.z, folder))
    if what == 'read':
        read(folder)
    if what == 'judge':
        judge(folder)
