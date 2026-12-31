"""The part of BOSS's northern sky that was observed first. It is a tenth, and has its own curve of the density with redshift (regions 1 and 2 of surveys.boss). Two things were wrong with it until version 1.1, found on 31 December 2026, after the real
surveys had been read with the final method.

1. surveys.flatten scales the galaxies in every patch of 0.9 degrees to the number that the survey should have there. For that number it took the weight of each place on the sky alone and left out that curve. So the flattened maps had 18% too many
   galaxies there in BOSS1 and 14% too few in BOSS2. All other samples have one curve for the whole sky. So neither the other samples nor the test set were touched, and our own mocks could not show the fault: they had no such region.
2. That our mocks of BOSS have no such region is the second fault. The voids there look a little different, also in a right map. Since version 1.2 mocks.py makes the same mocks with it (r00-early), and growth.py adds the difference to what we expect.

    python early.py real /data <v1.2> [flat]                              galaxies over expected ones around the voids of the real lists, in this region and outside. flat: the lists of the flattened maps, and all galaxies of both maps
    python early.py make /data <old|new|usual> <i> <BOSS1|BOSS2> <out>    mock i of r00 with such a region. The maps are flattened as in version 1.1 (old)
                                                                          or with the region's own curve (new), or not at all (usual), and searched. SURVEYS holds the mocks' galaxies, from recipes.py
    RULER=r00 python early.py chance /data <out>                          is the chance of being truly empty right there? For BOSS1 in the usual maps, in the mocks of simulation 0 (made with usual 0 to 3)
    RULER=r00 python early.py weights /data/flat64 <out>                  the weights with which the final method reads the two samples, and what it reads in the published mocks
    RULER=r00 python early.py read <out>                                  growth and stretch in the mocks: old, new, and as published in version 1.1 (base)
"""

import os
import sys
import glob
import time
import pickle
import shutil
import inspect
import numpy as np

NAMES = ('BOSS1', 'BOSS2')


def real(folder, lists, flat=''):
    import surveys
    from astropy.table import Table

    q = dict(np.load(folder + '/small/BOSS_NGC.npz'))
    region, place, g = q['region'], q['place'].astype('f8'), q['g'].astype('f8')
    at = region[surveys.pixel(g[0], g[1])]
    area = np.bincount(region, place, 3)
    for n in NAMES if flat else ():
        a, b = surveys.SLICES[n][1:]
        want = (q['dens'] * surveys.shells((a, b))).sum(1) * area
        k = (g[2] > a) & (g[2] < b)
        r = lambda w: (lambda x: x[2] / x[0])(np.bincount(at[k], w[k], 3) / want)
        curve = (q['dens'] * surveys.shells((a, b))).sum(1)[region]
        print(
            '%s, northern sky: the early region is %.3f of it. Galaxies over expected ones there, against the rest: %.3f in the usual maps, %.3f in the flattened ones, %.3f in those of version 1.1'
            % (
                n,
                area[2] / area.sum(),
                r(g[3]),
                *(r(surveys.flatten(g, p, a, b, 64)[3]) for p in (place * curve, place)),
            )
        )
    for k in ('large', 'small'):
        t = Table.read('%s/%s/%s.fits' % (lists, 'flat/real' if flat else 'real', k))
        s, c = (np.char.strip(np.asarray(t[a]).astype(str)) for a in ('sample', 'cap'))
        for n in NAMES:
            i = (s == n) & (c == 'NGC') & np.asarray(t['clear'], bool)
            q = t[i]
            r = region[surveys.pixel(np.asarray(q['ra'], 'f8'), np.asarray(q['dec'], 'f8'))]
            w, e = (np.asarray(q[a], 'f8') for a in ('w30', 'e30'))
            print(
                '%s, %s voids of the %s maps: galaxies over expected ones within 30 Mpc/h of their centres %.3f in the early region (%d voids), %.3f elsewhere (%d)'
                % (
                    n,
                    k,
                    'flattened' if flat else 'usual',
                    w[r == 2].sum() / e[r == 2].sum(),
                    (r == 2).sum(),
                    w[r == 0].sum() / e[r == 0].sum(),
                    (r == 0).sum(),
                )
            )


def region(folder, i, base='r00', usual=False):
    """BOSS as our mock i shows it (both caps), with this part of the sky: there it loses galaxies at random until their number changes with redshift as in the real survey. Flattened maps give the region back its mean density, so there only the form of the
    curve counts. usual: for maps that are not flattened, where the density counts, too (it can only go down)
    """
    import surveys as S
    import recipes

    g, place, _ = recipes.survey(base, i, folder, 'BOSS')
    q = np.load(S.source(folder) + '/small/BOSS_NGC.npz')
    region, D = q['region'], q['dens']
    area = np.bincount(region, place[0], 3)
    mean = (D * area[:, None]).sum(0) / area.sum()
    x = g[0]
    at = region[S.pixel(x[0], x[1])]
    d = S.dist(x[2])
    keep = np.ones(len(d))
    far = (S.MID > S.dist(0.2) + 5) & (S.MID < S.dist(0.75) - 5)
    for r in (1, 2):
        c = D[r] / np.maximum(mean, 1e-30)
        k = at == r
        keep[k] = np.interp(
            d[k], S.MID, np.clip(c / (1.0 if usual else c[far].max()), 0, 1)
        )  # the share of the galaxies that the region keeps at each distance
    use = np.random.default_rng([i, 5]).random(len(d)) < keep
    sky = place[0].copy()
    for r in (1, 2):
        sky[region == r] *= use[
            at == r
        ].mean()  # the map weight goes down by the share that is lost, as in the real survey's random points
    g[0] = [y[use] for y in x]
    return g, [sky, place[1]], region


def make(folder, how, i, name, out, caps=('NGC', 'SGC')):
    os.environ['FLAT'] = '0' if how == 'usual' else '64'
    import surveys as S
    import catalog
    import stats
    import recipes

    if how == 'old':
        t = inspect.getsource(S.load)
        a = " * (s['dens'] * shells((z0, z1))).sum(1)[s['region']]"
        assert a in t
        exec(t.replace(a, ''), S.__dict__)
        catalog.load = S.load  # the fault again
    t0 = time.time()
    i = int(i)
    work = '%s/work_%s_%04d_%s' % (out, how, i, name)
    shutil.rmtree(work, ignore_errors=True)
    g, place, r = region(folder, i, usual=how == 'usual')
    S.save(work, 'BOSS', g, place, r, reach=recipes.SEEN['BOSS'])
    s = catalog.spacing(name, work)
    to = '%s/%s/mocks/r00/%04d' % (out, how, i)
    os.makedirs(to, exist_ok=True)
    for c in caps:
        p = S.load(name, c, work)
        for k in ('large', 'small'):
            f = to + '/%s_%s_%s' % (name, c, k)
            t = catalog.table(p, catalog.ours(p, s if k == 'large' else 0.6 * s, s), s)
            t.write(f + '.fits', overwrite=True)
            np.savez(f + '.npz', **stats.stack(p, t))
            print(
                how,
                i,
                name,
                c,
                k,
                len(t),
                'voids, clear',
                int(t['clear'].sum()),
                '%.0f s' % (time.time() - t0),
                flush=True,
            )
    shutil.rmtree(work)


def chance(folder, out):
    import truth
    import surveys as S
    import universes
    from astropy.table import Table

    C = truth.chances(folder)
    region = np.load(folder + '/small/BOSS_NGC.npz')['region']
    M = [truth.Matter(folder, 0, z) for z in truth.OUTPUTS[:2]]
    for k in ('large', 'small'):
        Q = []
        for v in range(4):
            t = Table.read('%s/usual/mocks/r00/%04d/BOSS1_NGC_%s.fits' % (out, v, k))
            t = t[np.asarray(t['clear'], bool)]
            x = truth.xyz(t)
            z = np.asarray(t['z'], 'f8')
            o = truth.output('BOSS1', z)
            r = np.zeros(len(t))
            for q in (0, 1):
                r[o == q] = M[q](x[o == q], frame=universes.frame(0, v))['rank20']
            Q.append(
                np.stack(
                    [
                        region[S.pixel(np.asarray(t['ra'], 'f8'), np.asarray(t['dec'], 'f8'))],
                        z,
                        C[k]['BOSS1'](truth.clues(t)),
                        r < 0.1,
                    ],
                    1,
                )
            )
        r, z, p, y = np.concatenate(Q).T
        for a, b in ((2, 'in the early region'), (0, 'elsewhere')):
            for i, c in ((z < 0.43, 'below'), (z >= 0.43, 'above')):
                i = i & (r == a)
                print(
                    'BOSS1, %s voids %s, %s z = 0.43: %d in 4 mocks, chance %.3f, truly empty %.3f +- %.3f'
                    % (k, b, c, i.sum(), p[i].mean(), y[i].mean(), (p[i] * (1 - p[i])).sum() ** 0.5 / i.sum())
                )


def weights(flat, out):
    import growth as G

    P = {}
    for n in NAMES:
        s = G.Sample(n, flat, workers=int(os.environ.get('NUMBA_NUM_THREADS', 8)))
        r = G.Reader(s, G.CHOICES['main'])
        W = (r.A @ r.T @ r.I).T
        P[n] = dict(
            W=W,
            ref=r.ref,
            one=r.one,
            names=r.names,
            error=r.error(r.scatter()),
            q=r.q,
            base={
                10 * p + v: G.vector(G.grab(('r00', 10 * p + v, n, flat)), r.q)
                for p in range(10)
                for v in range(4)
            },
        )
        assert np.abs(r(r.M[0])[0] - (r.one + (r.M[0] - r.ref) @ W)).max() < 1e-9
        print(n, r.names, 'errors', np.round(P[n]['error'], 4), flush=True)
    pickle.dump(P, open(out + '/weights.pkl', 'wb'))


def read(out):
    import growth as G

    P = pickle.load(open(out + '/weights.pkl', 'rb'))
    for f in glob.glob(
        out + '/old/mocks/r00/*/BOSS*_SGC_*'
    ):  # the south has no such region: the same lists serve both
        g = f.replace('/old/', '/new/')
        if os.path.isdir(os.path.dirname(g)) and not os.path.exists(g):
            os.symlink(os.path.abspath(f), g)
    for n in NAMES:
        p = P[n]
        names = list(p['names'])
        value = lambda x: p['one'] + (x - p['ref']) @ p['W']
        have = [
            i
            for i in sorted(p['base'])
            if all(
                os.path.exists('%s/%s/mocks/r00/%04d/%s_%s_small.fits' % (out, w, i, n, c))
                for w in ('old', 'new')
                for c in ('NGC', 'SGC')
            )
        ]
        R = {
            w: np.array([value(G.vector(G.grab(('r00', i, n, out + '/' + w)), p['q'])) for i in have])
            for w in ('old', 'new')
        }
        R['base'] = np.array([value(p['base'][i]) for i in have])
        phase = np.array(have) // 10
        use = [names.index(k) for k in ('b', 'e')]
        print(
            '%s, %d mocks in %d simulations. The survey\'s own errors: growth %.3f, stretch %.4f'
            % (n, len(have), len(set(phase)), *(p['error'][j] for j in use))
        )
        for a, b, what in (
            ('old', 'new', 'published flattening less the repaired one'),
            ('old', 'base', 'published flattening less the same mock without the region'),
            ('new', 'base', 'repaired flattening less the same mock without the region'),
        ):
            d = R[a] - R[b]
            m = np.array([d[phase == q].mean(0) for q in np.unique(phase)])
            print(
                '   %-58s growth %+.4f +- %.4f (%+.2f of the error), stretch %+.4f +- %.4f (%+.2f)'
                % (
                    what,
                    *(
                        v
                        for j in use
                        for v in (
                            m[:, j].mean(),
                            m[:, j].std(ddof=1) / len(m) ** 0.5,
                            m[:, j].mean() / p['error'][j],
                        )
                    ),
                )
            )


if __name__ == '__main__':
    {'real': real, 'make': make, 'chance': chance, 'weights': weights, 'read': read}[sys.argv[1]](
        *sys.argv[2:]
    )
