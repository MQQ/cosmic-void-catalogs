"""Do the voids of the real surveys stay when a choice of ours changes?

    python test_robust.py /data LRG2 NGC
    python test_robust.py sets abacus 0 5 /data       the two sets of lists that we publish, from the usual maps and from the flat ones (real: sets real 0 1): how many voids do both have?

Each choice is changed alone, the voids are searched again, and we ask how many of the voids clear of the edges are found again. Positions are compared on the sky and in redshift, turned into distances with our own
cosmology, so a change of cosmology alone moves nothing.
    cosmology  a flat universe with matter density 0.29 or 0.34 instead of 0.3152
    weights    no weights for uneven imaging, or no weights at all
    randoms    the map of the sky from other random points: files 9 to 17 against files 0 to 8 (DESI)
    noise      a tenth of the galaxies left out: what the choices should be compared with"""

import os
import sys
import numpy as np
from scipy.spatial import cKDTree
import surveys
import catalog
import voids


def run(folder, name, cap, om=None):
    keep = surveys.OM, surveys._d
    if om:
        surveys.OM = om
        surveys._d = np.r_[
            0,
            surveys.cumulative_trapezoid(
                2997.92458 / np.sqrt(om * (1 + surveys._z) ** 3 + 1 - om), surveys._z
            ),
        ]
    p = surveys.load(name, cap, folder)
    s = catalog.spacing(name, folder)
    out = {}
    for k, f in (('large', 1.0), ('small', 0.6)):
        t = catalog.table(p, catalog.ours(p, f * s, s), s)
        out[k] = dict(
            ra=np.asarray(t['ra']),
            dec=np.asarray(t['dec']),
            z=np.asarray(t['z']),
            clear=np.asarray(t['clear']),
            depth=np.asarray(t['depth']),
            n=np.asarray(t['w30']) / np.asarray(t['e30']),
            r=np.asarray(t['r_half']),
            sigma=f * s,
        )
    surveys.OM, surveys._d = keep
    return out


def compare(tag, a, b):
    for k in a:
        u, v = a[k], b[k]
        x, y = (surveys.xyz(q['ra'], q['dec'], surveys.dist(q['z'])) for q in (u, v))
        d, j = cKDTree(y).query(x)
        ok = u['clear'] & (np.abs(u['z'] - np.median(u['z'])) < 9)
        hit = d < 0.5 * u['sigma']
        q = ok & hit
        r = u['r'] / v['r'][j]
        r = r[q & np.isfinite(r)]
        print(
            '%-34s %-5s: %6d voids clear, now %6d | found again within half a smoothing length %.3f, within a tenth %.3f | the emptiest tenth %.3f | typical move %.2f Mpc/h | r_half changes by %.1f%% (scatter), %.1f%% on average | depth by %.3f'
            % (
                tag,
                k,
                ok.sum(),
                v['clear'].sum(),
                hit[ok].mean(),
                (d[ok] < 0.1 * u['sigma']).mean(),
                hit[ok & (u['n'] < np.quantile(u['n'][ok], 0.1))].mean(),
                np.median(d[q]),
                100 * 1.48 * np.median(np.abs(r - np.median(r))),
                100 * (np.median(r) - 1),
                np.std(u['depth'][q] - v['depth'][j[q]]),
            ),
            flush=True,
        )


def sets(which, a, b, folder):
    """voids clear of the edges in one set, and how many the other set has within half a smoothing length. By chance: the same with one list turned by 5 degrees around the axis of the sky, which keeps the distances and most of the area"""
    from astropy.table import Table

    turn = np.deg2rad(5)
    R = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    for k in ('large', 'small'):
        for n in surveys.SLICES:
            Q = []
            for i in range(a, b):
                src = [
                    folder + x + ('/catalogs' if which == 'real' else '/mocks/%s/%04d' % (which, i))
                    for x in ('', '/flat64')
                ]
                for cap in surveys.CAPS:
                    if not all(os.path.exists('%s/%s_%s_%s.fits' % (s, n, cap, k)) for s in src):
                        continue
                    T = [Table.read('%s/%s_%s_%s.fits' % (s, n, cap, k)) for s in src]
                    X = [
                        np.stack([np.asarray(t[c], 'f8') for c in ('x_mpch', 'y_mpch', 'z_mpch')], 1)
                        for t in T
                    ]
                    ok = [np.asarray(t['clear']).astype(bool) for t in T]
                    s = float(T[0]['sigma'][0])
                    near = lambda x, y: cKDTree(y).query(x)
                    d, j = near(X[0], X[1])
                    e, _ = near(X[1], X[0])
                    c, _ = near(X[0] @ R.T, X[1])
                    r = np.asarray(T[0]['r_half']) / np.asarray(T[1]['r_half'])[j]
                    hit = ok[0] & (d < 0.5 * s)
                    good = hit & np.isfinite(r)
                    p = (
                        np.asarray(T[0]['p_empty'])[hit] - np.asarray(T[1]['p_empty'])[j[hit]]
                        if all('p_empty' in t.colnames for t in T)
                        else np.zeros(0)
                    )
                    Q.append(
                        (
                            ok[0].sum(),
                            hit.sum(),
                            ok[1].sum(),
                            (ok[1] & (e < 0.5 * s)).sum(),
                            (ok[0] & (c < 0.5 * s)).sum(),
                            d[hit],
                            r[good],
                            (hit & (np.asarray(T[0]['p_empty']) > 0.8)).sum() if len(p) else 0,
                            (ok[0] & (np.asarray(T[0]['p_empty']) > 0.8)).sum() if len(p) else 0,
                            p,
                        )
                    )
            if not Q:
                continue
            N = [sum(q[i] for q in Q) for i in range(5)]
            d, r, p = (np.concatenate([q[i] for q in Q]) for i in (5, 6, 9))
            sure = sum(q[7] for q in Q), sum(q[8] for q in Q)
            print(
                '%-5s %-8s %7d voids clear of the edges, %.3f of them in the flat set too (by chance %.3f) | %7d in the flat set, %.3f of them in the usual one | typical move %.2f Mpc/h | r_half differs by %.1f%% (scatter)'
                % (
                    k,
                    n,
                    N[0],
                    N[1] / N[0],
                    N[4] / N[0],
                    N[2],
                    N[3] / N[2],
                    np.median(d),
                    148 * np.median(np.abs(r - np.median(r))),
                )
                + (
                    ' | of those with a chance above 0.8, %.3f are in both; the chance differs by %.3f (scatter), %+.3f on average'
                    % (sure[0] / sure[1], p.std(), p.mean())
                    if len(p)
                    else ''
                ),
                flush=True,
            )


if __name__ == '__main__':
    if sys.argv[1] == 'sets':
        sets(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
        sys.exit()
    folder, name, cap = sys.argv[1:4]
    kinds = surveys.SLICES[name][0]
    work = '/dev/shm/robust_%s_%s' % (name, cap)
    base = run(folder, name, cap)
    print('---', name, cap)
    for om in (0.29, 0.34):
        compare('matter density %g' % om, base, run(folder, name, cap, om))

    def changed(f, tag):
        os.makedirs(work + '/small', exist_ok=True)
        for k in kinds:
            S = [
                {
                    q: np.load(folder + '/small/%s_%s.npz' % (k, c))[q]
                    for q in ('g', 'place', 'region', 'dens')
                }
                for c in surveys.CAPS
            ]
            gals, place = zip(*[f(k, c, s) for c, s in zip(surveys.CAPS, S)])
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                surveys.save(
                    work,
                    k,
                    [list(g.astype('f8')) for g in gals],
                    [p.astype('f8') for p in place],
                    S[0]['region'],
                    (
                        None
                        if k != 'BOSS'
                        else [
                            s['dens']
                            * surveys.shells(surveys.REACH[k])
                            * np.bincount(
                                s['region'],
                                s['place'].astype('f8') / np.median(s['place'][s['place'] > 0]),
                                len(s['dens']),
                            )[:, None]
                            * 4
                            * np.pi
                            / surveys.NPIX
                            for s in S
                        ]
                    ),
                )
        compare(tag, base, run(work, name, cap))

    def imaging(k, c, s):
        import fitsio

        g = s['g'].copy()
        if k == 'BOSS':
            import astropy.io.fits as pf

            with pf.open(
                folder + '/raw/boss/%s.fits.gz' % ('North' if c == 'NGC' else 'South'), memmap=False
            ) as h:
                d = h[1].data
                w = np.asarray(d['WEIGHT_SYSTOT'], 'f8')[
                    (d['Z'] > surveys.REACH[k][0]) & (d['Z'] < surveys.REACH[k][1])
                ]
        else:
            d = fitsio.read(
                folder + '/raw/desi/%s_%s.fits' % (surveys.FILES[k][0], c),
                columns=['TARGETID', 'Z', 'WEIGHT_SYS'],
            )
            d = d[np.isin(d['TARGETID'], surveys.luminous(folder))] if k == 'BGS20' else d
            w = d['WEIGHT_SYS'][(d['Z'] > surveys.REACH[k][0]) & (d['Z'] < surveys.REACH[k][1])]
        assert len(w) == g.shape[1]
        g[3] /= w
        print('   scatter of the imaging weights of %s %s: %.3f' % (k, c, w.std()), flush=True)
        return g, s['place']

    if name != 'SDSS':
        changed(imaging, 'no weights for uneven imaging')
    changed(
        lambda k, c, s: (np.stack([*s['g'][:3], np.ones(s['g'].shape[1])]), s['place']), 'no weights at all'
    )
    changed(
        lambda k, c, s: (
            s['g'][:, np.random.default_rng([3, len(k)]).random(s['g'].shape[1]) > 0.1],
            s['place'],
        ),
        'a tenth of the galaxies left out',
    )
    if name not in ('SDSS', 'BOSS1', 'BOSS2') and '-randoms' in sys.argv:
        half = {
            k: surveys.desi(folder, k, 0, 9, surveys.luminous(folder) if k == 'BGS20' else None)[1]
            for k in kinds
        }
        changed(lambda k, c, s: (s['g'], half[k][surveys.CAPS.index(c)]), 'random points: files 0 to 8')
        half = {
            k: surveys.desi(folder, k, 9, 18, surveys.luminous(folder) if k == 'BGS20' else None)[1]
            for k in kinds
        }
        changed(lambda k, c, s: (s['g'], half[k][surveys.CAPS.index(c)]), 'random points: files 9 to 17')
    import shutil

    shutil.rmtree(work, ignore_errors=True)
