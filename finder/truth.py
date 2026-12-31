"""Which voids of the AbacusSummit mocks are truly empty, and the chance that a void is, learned on some mocks and tested on others.

    python truth.py mark 0-9 /data       the matter around every void of these mocks, from three simulation outputs (matter.py)  ->  /data/mocks/abacus/0000/truth.npz
    python truth.py own r00 /data        the matter around the voids of our own surveys (recipes.py; or c000 of universes.py)  ->  /data/mocks/r00/0021/truth.npz
    python truth.py show 0-9 /data       how many are truly empty, for each slice, finder and edge flag
    python truth.py learn 0-5 6-9 /data  learns the chance on the first mocks, tests it on the others, then learns from all of them  ->  /data/chance_large.pkl and so on
    python truth.py give [ez,cut] /data  writes the chance into every list, real and mock (or only into these sets), as the column p_empty
    python truth.py strain 0-9 /data     does the chance hold in changed universes (mocks.VARIANTS), whose galaxies cluster less or move faster than those it was learned from?
    python truth.py recipe /data         does it hold if the galaxies sit in their halos in another way? (After c000 taught it. After r00: python truth.py recipes /data)
    python truth.py fresh /data /data/new    rule 4 of the test set (docs/test-set.md), once: the chance as it was learned in the first folder, in our own surveys of the second one, whose simulations nothing was learned from

The chance is learned from mocks whose galaxies cluster like the real ones: DESI's AbacusSummit mocks, and our own surveys in the same simulations (r00 of recipes.py, ten phases) for SDSS, BGS20, BOSS1 and BOSS2. BOSS's own
mocks come without matter. In version 1.0 of the catalogs (RULER=c000 in the environment) our own surveys were c000 of universes.py, six phases, and SDSS learned from DESI's mocks. For VIDE's voids this is still so. The first chances of these three (RULER=old in the environment, /data/chance_large_old.pkl) came from DESI's mocks, thinned to BOSS's density (mocks.py, 'thin'). They were too high by 3 points, because
the galaxies of these mocks cluster too little. The test in changed universes (strain) was made with them.

Mock i lies in simulation ph00i: its place in the box is (x + 1000) modulo 2000 on every axis, with x from surveys.xyz (test_mocks.py phases). The voids are found in redshift space, so each centre is
first moved back by the mean motion of the matter around it. Truly empty: the matter within 20 Mpc/h of the centre is among the emptiest tenth of all places. For the two dense samples, SDSS and
BGS20, whose voids are half as large: within 10 Mpc/h. The matter is that of the simulation output which the mock's galaxies come from: z = 0.2 for the bright ones, 0.5 for the red ones below z = 0.6, 0.8 beyond.
"""

import sys
import os
import glob
import pickle
import numpy as np
from scipy.ndimage import map_coordinates
import surveys
import voids
from surveys import CAPS

SLICES, THIN, KINDS, RADII = (
    ('SDSS', 'BGS20', 'BGS', 'LRG1', 'LRG2', 'LRG+ELG'),
    ('BOSS1', 'BOSS2'),
    ('large', 'small', 'vide'),
    (10, 20, 30),
)
BOX = 2000.0
OUTPUTS = ('0.200_fine', '0.500', '0.800')


def near(n):
    return 10 if n in ('SDSS', 'BGS20') else 20  # within so many Mpc/h of the centre


def output(n, z):
    z = np.asarray(z)
    return np.where(
        (n in ('SDSS', 'BGS20', 'BGS')) | ((n == 'BOSS1') & (z < 0.4)), 0, np.where(z < 0.6, 1, 2)
    )  # which simulation output a void's galaxies come from


ALIKE = {
    'BOSS1': ('BGS', 'LRG1'),
    'BOSS2': ('LRG1', 'LRG2'),
}  # a test of how much the chance depends on the mocks being like the survey: learned from other samples, not from those made for it
OLD = '_old' if os.environ.get('RULER') == 'old' else ''


def ours():
    """our own surveys that teach the chance: which, for which samples, and in how many phases"""
    from growth import OURS, RULER

    return ('r00', ('SDSS',) + OURS, 10) if RULER == 'r00' else ('c000', OURS, 6)


def balls(d, R):
    """the mean of the grid within R of each cell's centre"""
    import scipy.fft as sf

    N = len(d)
    k = [2 * np.pi * np.fft.fftfreq(N, BOX / N)] * 2 + [2 * np.pi * np.fft.rfftfreq(N, BOX / N)]
    q = (
        np.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2).astype('f4')
        * R
    )
    q[0, 0, 0] = 1
    w = 3 * (np.sin(q) - q * np.cos(q)) / q**3
    w[0, 0, 0] = 1
    return sf.irfftn(sf.rfftn(d.astype('f4'), workers=voids.NT) * w, s=d.shape, workers=voids.NT)


def at(f, y):
    N = len(f)
    return map_coordinates(f, (y * N / BOX - 0.5).T % N, order=1, mode='grid-wrap')


class Matter:
    def __init__(s, folder, i, z='0.800'):
        m = np.load(folder + '/matter/ph%03d_z%s.npz' % (i, z))
        s.v = [balls(q, 15.0) for q in m['v']]
        s.delta = m['delta'].astype('f4')
        s.f = {R: balls(s.delta, R) for R in RADII}
        j = len(s.delta) // 200
        s.rank = {R: np.quantile(q[::j, ::j, ::j], np.linspace(0, 1, 2001)) for R, q in s.f.items()}

    def back(s, x, frame=None):
        """from where a void is seen to where it is: without the mean motion of the matter around it. Positions in the box. frame: how the survey is turned and shifted in the box (universes.py)"""
        x, a = (x, 1000.0) if frame is None else (x @ frame[0], -frame[1])
        n = x / np.sqrt((x**2).sum(1))[:, None]
        y = x + a
        for _ in range(2):
            v = sum(at(s.v[b], y % BOX) * n[:, b] for b in range(3))
            y = x + a - v[:, None] * n
        return y % BOX

    def __call__(s, x, back=True, frame=None):
        """share of all places with less matter within R, for each R, and the matter contrast there"""
        y = s.back(x, frame) if back else (x + 1000.0) % BOX
        d = {R: at(q, y) for R, q in s.f.items()}
        return {'delta%d' % R: q.astype('f4') for R, q in d.items()} | {
            'rank%d' % R: np.interp(q, s.rank[R], np.linspace(0, 1, 2001)).astype('f4') for R, q in d.items()
        }


def lists(folder, i, sets=('abacus', 'thin')):
    from astropy.table import Table

    for w in sets:
        for n in (
            THIN if w.startswith('thin') else SLICES + THIN if w[0] in 'cru' and w[1:].isdigit() else SLICES
        ):
            for c in CAPS:
                for k in KINDS:
                    f = folder + '/mocks/%s/%04d/%s_%s_%s.fits' % (w, i, n, c, k)
                    if os.path.exists(f):
                        yield n, c, k, Table.read(f)


def taught(folder, ids):
    """the lists that the chance is learned from: the simulation, the sample, the sky, the finder, the list, and for each void the share of all places with less matter around them"""
    mine, names, phases = ours()
    there = lambda j: os.path.exists(folder + '/mocks/%s/%04d/truth.npz' % (mine, j))
    for w, i, j in [(w, i, i) for i in ids for w in ('abacus', 'thin')] + [
        (mine, i, 10 * i + v) for i in range(phases) for v in range(4) if not OLD and there(10 * i + v)
    ]:
        T = np.load(folder + '/mocks/%s/%04d/truth.npz' % (w.replace('thin', 'abacus'), j))
        for n, c, k, t in lists(folder, j, (w,)):
            if (w == mine) == (n in names and not OLD) and '%s_%s_%s_rank20' % (n, c, k) in T.files:
                yield i, n, c, k, t, T['%s_%s_%s_rank%d' % (n, c, k, near(n))]


def halves(n, i, first, then):
    """which voids teach and which test: other simulations. Of those with our own surveys the first half teaches and the second half tests"""
    _, names, phases = ours()
    o = np.isin(n, names) & (not OLD)
    return np.where(o, i < phases // 2, (i >= first[0]) & (i <= first[1])), np.where(
        o, i >= phases // 2, (i >= then[0]) & (i <= then[1])
    )


def chances(folder):
    return {
        k: pickle.load(open(folder + '/chance_%s%s.pkl' % (k, OLD), 'rb'))
        for k in KINDS
        if os.path.exists(folder + '/chance_%s%s.pkl' % (k, OLD))
    }  # the flat maps have no VIDE


def xyz(t):
    return np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1)


def clues(t):
    """what the chance is judged by. Nothing here depends on which survey it is, so what DESI's mocks teach can be used for BOSS"""
    g = lambda c: np.asarray(t[c], 'f8')
    s = t.meta['SPACING']
    R = (10, 16, 20, 30, 44)
    out = [np.log((g('w%d' % r) + 1) / (g('e%d' % r) + 1)) for r in R] + [
        np.log(g('e20') + 1),
        np.minimum(np.nan_to_num(g('r_half'), nan=99.0), 99.0) / 20,
        g('cover20'),
        g('cover'),
    ]
    out += (
        [
            g('r_vide') / s,
            np.log(np.maximum(g('vide_central'), 1e-3)),
            np.log(np.maximum(g('vide_contrast'), 1e-3)),
            g('vide_edge') > 0,
        ]
        if 'r_vide' in t.colnames
        else [g('depth'), g('r_core') / s, np.log(np.maximum(g('curve1') + g('curve2') + g('curve3'), 1e-3))]
    )
    return np.stack(out, 1).astype('f8')


class Chance:
    """logistic regression on the clues, their squares and products"""

    def fit(s, X, y):
        from sklearn.linear_model import LogisticRegression

        s.m, s.d = X.mean(0), X.std(0) + 1e-9
        s.f = LogisticRegression(C=0.1, max_iter=3000).fit(s.wide(X), y)
        return s

    def wide(s, X):
        Z = np.clip((X - s.m) / s.d, -4, 4)
        i, j = np.triu_indices(Z.shape[1])
        return np.concatenate([Z, Z[:, i] * Z[:, j]], 1)

    def __call__(s, X):
        return s.f.predict_proba(s.wide(X))[:, 1] if len(X) else np.zeros(0)


def report(tag, p, y):
    e = np.linspace(0, 1, 11)
    k = np.digitize(p, e[1:-1])
    n = np.bincount(k, minlength=10)
    a, b = np.bincount(k, p, 10) / np.maximum(n, 1), np.bincount(k, y, 10) / np.maximum(n, 1)
    ok = n > 100
    o = np.argsort(-p)
    w = np.abs(a - b)[ok].max() if ok.any() else np.nan
    print(
        '%-26s %7d voids, truly empty %.3f, expected %.3f | error of the chance (Brier) %.4f, knowing only the average %.4f | largest miss of a bin %.3f | the safest tenth: %.3f | '
        % (
            tag,
            len(y),
            y.mean(),
            p.mean(),
            ((p - y) ** 2).mean(),
            y.mean() * (1 - y.mean()),
            w,
            y[o[: len(o) // 10]].mean(),
        )
        + ' '.join('%.2f:%.2f' % (u, v) for u, v, q in zip(a, b, ok) if q),
        flush=True,
    )
    return w


def stamp(job):
    """the chance of every void of one list, written into the list"""
    from astropy.table import Table

    folder, f = job
    n, _, k = os.path.basename(f)[:-5].split('_')
    t = Table.read(f)
    m = chances(folder)[k].get(n)
    p = m(clues(t)).astype('f4') if m else np.full(len(t), np.nan, 'f4')
    t['p_empty'] = p
    t.write(f + '.new', format='fits', overwrite=True)
    os.replace(f + '.new', f)
    ok = np.asarray(t['clear'])
    return (
        '%-24s %6d voids, %6d clear, %6.0f of these truly empty by the sum of their chances (%.3f), %5d with a chance above 0.9'
        % (os.path.basename(f), len(t), ok.sum(), p[ok].sum(), p[ok].mean(), (p[ok] > 0.9).sum())
        if '/catalogs/' in f
        else None
    )


def main():
    job, folder = sys.argv[1], sys.argv[-1]
    a, b = map(int, (sys.argv[2] + '-0').split('-')[:2]) if '-' in sys.argv[2] else (0, 0)
    if job == 'learn':
        c, d = map(int, sys.argv[3].split('-'))
        Q = {k: [] for k in KINDS}
        for i, n, cap, k, t, r in taught(folder, range(min(a, c), max(b, d) + 1)):
            Q[k].append((n, i, clues(t), r < 0.1, np.asarray(t['clear'])))
        for k in KINDS:
            if not any(q[0] == 'BOSS1' for q in Q[k]) and not OLD:
                print('---', k, 'stays as it is: these surveys have no such lists')
                continue
            n, i, X, y, ok = (
                np.concatenate([np.full(len(q[2]), q[z]) if z < 2 else q[z] for q in Q[k]]) for z in range(5)
            )
            use, test = halves(n, i, (a, b), (c, d))
            final = {}
            print('---', k)
            for s in SLICES + THIN:
                if not (n == s).any():
                    continue
                m = Chance().fit(X[use & (n == s)], y[use & (n == s)])
                for tag, q in ((', clear', ok), (', near an edge', ~ok)):
                    q = q & test & (n == s)
                    report(s + tag, m(X[q]), y[q])
                if s in ALIKE:
                    q = (use if OLD else i < ours()[2] // 2) & np.isin(n, ALIKE[s])
                    m = Chance().fit(X[q], y[q])
                    q = test & (n == s) & ok
                    report(s + ', from ' + ' and '.join(ALIKE[s]), m(X[q]), y[q])
                final[s] = Chance().fit(X[n == s], y[n == s])
            pickle.dump(
                final, open(folder + '/chance_%s%s.pkl' % (k, OLD), 'wb')
            )  # for the lists: learned from all of these mocks
    if job == 'give':
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(min(48, os.cpu_count() // 2)) as ex:
            sets = (
                sys.argv[2].split(',')
                if len(sys.argv) > 3
                else ['real'] + [os.path.basename(d) for d in glob.glob(folder + '/mocks/*')]
            )
            for line in ex.map(
                stamp,
                [
                    (folder, f)
                    for s in sets
                    for f in sorted(
                        glob.glob(
                            folder
                            + ('/catalogs/*_?GC_*.fits' if s == 'real' else '/mocks/%s/????/*_?GC_*.fits' % s)
                        )
                    )
                    if os.path.basename(f).split('_')[0]
                    in os.environ.get('ONLY', os.path.basename(f).split('_')[0]).split(',')
                ],
                chunksize=4,
            ):
                if line:
                    print(line, flush=True)
    if job == 'mark':
        for i in range(a, b + 1):
            out = {}
            L = list(lists(folder, i))
            T = [np.broadcast_to(output(n, t['z']), len(t)) for n, _, _, t in L]
            for o, z in enumerate(OUTPUTS):
                if not any((q == o).any() for q in T):
                    continue
                M = Matter(folder, i, z)
                for (n, c, k, t), q in zip(L, T):
                    j = np.flatnonzero(q == o)
                    if not len(j):
                        continue
                    for name, v in M(xyz(t)[j]).items():
                        out.setdefault('%s_%s_%s_%s' % (n, c, k, name), np.full(len(t), np.nan, 'f4'))[j] = v
                del M
            np.savez(folder + '/mocks/abacus/%04d/truth.npz' % i, **out)
            print(i, 'marked', len(L), 'lists', flush=True)
    if job == 'own':
        import universes

        when = lambda f: os.path.getmtime(f) if os.path.exists(f) else 0
        for i in range(25):  # what is not marked yet, or has a newer list
            here = lambda w, v: folder + '/mocks/%s/%04d' % (w, 10 * i + v)
            new = [
                (w, v)
                for w in sys.argv[2].split(',')
                for v in range(4)
                if os.path.isdir(here(w, v))
                and max([when(f) for f in glob.glob(here(w, v) + '/*_*_*.fits')], default=0)
                > when(here(w, v) + '/truth.npz')
            ]
            L = [(w, v, *q) for w, v in new for q in lists(folder, 10 * i + v, (w,))]
            out = {k: {} for k in new}
            if not L:
                continue
            for o, z in enumerate(OUTPUTS):
                M = Matter(folder, i, z)
                for w, v, n, c, k, t in L:
                    j = np.flatnonzero(np.broadcast_to(output(n, t['z']), len(t)) == o)
                    if not len(j):
                        continue
                    for name, x in M(xyz(t)[j], frame=universes.frame(i, v)).items():
                        out[w, v].setdefault('%s_%s_%s_%s' % (n, c, k, name), np.full(len(t), np.nan, 'f4'))[
                            j
                        ] = x
                del M
            for (w, v), x in out.items():
                if x:
                    np.savez(here(w, v) + '/truth.npz', **x)
            print(
                'phase',
                i,
                'marked',
                len(L),
                'lists of',
                ', '.join('%s %d' % (w, 10 * i + v) for w, v in new),
                flush=True,
            )
    if (
        job == 'recipes'
    ):  # the chance as it was learned, in surveys whose galaxies sit in their halos in another way, and in DESI's mocks
        C = chances(folder)
        S = {}
        for w in ['r%02d' % r for r in range(15)] + ['abacus']:
            for i, j in (
                [(i, i) for i in range(10)]
                if w == 'abacus'
                else [(i, 10 * i + v) for i in range(10) for v in range(4)]
            ):
                f = folder + '/mocks/%s/%04d/truth.npz' % (w, j)
                if not os.path.exists(f):
                    continue
                T = np.load(f)
                for n, c, k, t in lists(folder, j, (w,)):
                    if k == 'vide' or '%s_%s_%s_rank20' % (n, c, k) not in T.files:
                        continue
                    ok = np.asarray(t['clear'])
                    S.setdefault((n, k, w), []).append(
                        (C[k][n](clues(t)[ok]), T['%s_%s_%s_rank%d' % (n, c, k, near(n))][ok] < 0.1)
                    )
        for (n, k, w), q in sorted(S.items(), key=lambda x: ((SLICES + THIN).index(x[0][0]), x[0][1:])):
            report('%s, %s, %s' % (n, k, w), *(np.concatenate(x) for x in zip(*q)))
    if job == 'fresh':
        C = chances(sys.argv[2])
        S = {}
        bad = []
        for i in range(10, 25):
            for v in range(4):
                f = folder + '/mocks/r00/%04d/truth.npz' % (10 * i + v)
                if not os.path.exists(f):
                    continue
                T = np.load(f)
                for n, c, k, t in lists(folder, 10 * i + v, ('r00',)):
                    S.setdefault((n, k), []).append(
                        (
                            C[k][n](clues(t)),
                            T['%s_%s_%s_rank%d' % (n, c, k, near(n))] < 0.1,
                            np.asarray(t['clear']),
                            np.full(len(t), i),
                        )
                    )
        for (n, k), q in sorted(
            S.items(), key=lambda x: (KINDS.index(x[0][1]), (SLICES + THIN).index(x[0][0]))
        ):
            p, y, ok, i = (np.concatenate(x) for x in zip(*q))
            report('%s, %s, near an edge' % (n, k), p[~ok], y[~ok])
            p, y = p[ok], y[ok]
            report('%s, %s, clear' % (n, k), p, y)
            b = np.clip((p * 10).astype(int), 0, 9)
            m = np.bincount(b, minlength=10)
            d = (np.bincount(b, p, 10) - np.bincount(b, y, 10)) / np.maximum(m, 1)
            w = np.abs(d[m >= 200]).max() if (m >= 200).any() else 0.0
            good = w <= 0.10 and abs(p.mean() - y.mean()) <= 0.05
            bad += [] if good else ['%s %s' % (n, k)]
            print(
                'RULE 4: %s, %s: all together %+.3f (allowed 0.05), the worst tenth %.3f (allowed 0.10), %d simulations: %s'
                % (n, k, p.mean() - y.mean(), w, len(np.unique(i[ok])), 'passed' if good else 'FAILED'),
                flush=True,
            )
        print(
            'RULE 4: %d of %d passed%s'
            % (len(S) - len(bad), len(S), ', not: ' + ', '.join(bad) if bad else '')
        )
    if job == 'strain':
        S = {}
        C = chances(folder)
        for i in range(a, b + 1):
            L = [
                (v, n, k, t)
                for v in ('', '-weak', '-slow', '-fast', '-hot')
                for n, _, k, t in lists(folder, i, ('abacus' + v, 'thin' + v))
                if k != 'vide'
            ]
            for o, z in enumerate(OUTPUTS):
                M = Matter(folder, i, z)
                for v, n, k, t in L:
                    j = np.flatnonzero(
                        (np.broadcast_to(output(n, t['z']), len(t)) == o) & np.asarray(t['clear'])
                    )
                    if len(j):
                        X = clues(t)[j]
                        S.setdefault((n, k, v), []).append(
                            (C[k][n](X), M(xyz(t)[j])['rank%d' % near(n)] < 0.1, X, np.full(len(j), i))
                        )
                del M
            print(i, 'done', flush=True)
        for (n, k, v), q in sorted(S.items(), key=lambda x: ((SLICES + THIN).index(x[0][0]), x[0][1])):
            p, y, X, i = (np.concatenate(x) for x in zip(*q))
            report('%s, %s%s' % (n, k, ', ' + v[1:] if v else ''), p, y)
            if v == '-weak':
                m = Chance().fit(X[i % 2 == 0], y[i % 2 == 0])
                p, y, X, i = (np.concatenate(x) for x in zip(*S[n, k, '']))
                report(
                    '%s, %s, learned from weak' % (n, k), m(X[i % 2 == 1]), y[i % 2 == 1]
                )  # as if the galaxies of the real survey clustered 11% more than those of its mocks
    if job == 'recipe':
        import universes
        from astropy.table import Table
        from growth import OURS

        S = {}
        C = chances(folder)
        real = lambda n, k: [Table.read(folder + '/catalogs/%s_%s_%s.fits' % (n, c, k)) for c in CAPS]
        for i in range(
            10
        ):  # the samples that learned from our own surveys: does it hold in DESI's mocks, whose recipe is another one, and whose galaxies cluster less?
            T = np.load(folder + '/mocks/abacus/%04d/truth.npz' % i)
            for n, c, k, t in lists(folder, i):
                if n in OURS:
                    ok = np.asarray(t['clear'])
                    X = clues(t)[ok]
                    S.setdefault((n, k, "in DESI's mocks"), []).append(
                        (
                            C[k][n](X),
                            T['%s_%s_%s_rank%d' % (n, c, k, near(n))][ok] < 0.1,
                            X,
                            np.full(ok.sum(), i),
                        )
                    )
        for i in universes.PHASES:
            L = [
                (w, v, n, k, t)
                for w in ('c000', 'c000s')
                for v in universes.VIEWS
                for n, _, k, t in lists(folder, 10 * i + v, (w,))
                if not (w == 'c000' and n in OURS)
            ]
            for o, z in enumerate(OUTPUTS):
                M = Matter(folder, i, z)
                for w, v, n, k, t in L:
                    j = np.flatnonzero(
                        (np.broadcast_to(output(n, t['z']), len(t)) == o) & np.asarray(t['clear'])
                    )
                    if len(j):
                        X = clues(t)[j]
                        S.setdefault((n, k, w), []).append(
                            (
                                C[k][n](X),
                                M(xyz(t)[j], frame=universes.frame(i, v))['rank%d' % near(n)] < 0.1,
                                X,
                                np.full(len(j), i),
                            )
                        )
                del M
            print(i, 'done', flush=True)
        for (n, k, w), q in sorted(S.items(), key=lambda x: ((SLICES + THIN).index(x[0][0]), x[0][1:])):
            p, y, X, i = (np.concatenate(x) for x in zip(*q))
            report('%s, %s, %s' % (n, k, w), p, y)
            m = Chance().fit(X[i % 2 == 0], y[i % 2 == 0])
            report('%s, %s, %s, learned there' % (n, k, w), m(X[i % 2 == 1]), y[i % 2 == 1])
            m = Chance().fit(X, y)
            R = [t[np.asarray(t['clear'])] for t in real(n, k)]
            a, b = (np.concatenate([f(clues(t)) for t in R]) for f in (C[k][n], m))
            print(
                '    the real survey: truly empty %.3f by the chance in its list, %.3f if learned there | the two differ by %.3f (rms) and %.3f at most for 95%% of the voids'
                % (a.mean(), b.mean(), ((a - b) ** 2).mean() ** 0.5, np.quantile(np.abs(a - b), 0.95)),
                flush=True,
            )
    if job == 'show':
        S = {}
        for i, n, c, k, t, r in taught(folder, range(a, b + 1)):
            S.setdefault((n, k), []).append((r, np.asarray(t['clear']), np.asarray(t['r_half'])))
        for (n, k), q in sorted(S.items(), key=lambda x: (SLICES + THIN).index(x[0][0])):
            r, ok, s = (np.concatenate(x) for x in zip(*q))
            big = ok & (s > np.nanmedian(s[ok]))
            print(
                '%-8s %-5s: %7d voids, %.3f truly empty | clear %7d, %.3f | the larger half of these %.3f | not clear %.3f | in the emptiest third: clear %.3f'
                % (
                    n,
                    k,
                    len(r),
                    (r < 0.1).mean(),
                    ok.sum(),
                    (r[ok] < 0.1).mean(),
                    (r[big] < 0.1).mean(),
                    (r[~ok] < 0.1).mean(),
                    (r[ok] < 1 / 3).mean(),
                ),
                flush=True,
            )


if __name__ == '__main__':
    import truth

    truth.main()  # by its own name, so that the saved chances can be read again elsewhere
