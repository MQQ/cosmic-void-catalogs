"""The statistics of the void catalogs, real surveys against the official mocks. What they mean is in the paper.

    python results.py /data                  tables; every number also goes to /data/results.npz, for the figures
    AGAINST=r00 python results.py /data      what to expect comes from our own surveys (recipes.py), whose galaxies cluster like the real ones, for all samples. The scatter stays that of the official mocks  -> /data/results_r00.npz

It needs the lists (job.py), census.py, fields.py and cluster.py. Only voids clear of the edges. For DESI the mocks' mean comes from AbacusSummit and the scatter from the EZmocks, for BOSS both come from the
Patchy mocks, for SDSS and DESI's galaxies down to -20 both from the 25 AbacusSummit mocks (with so few, neighbouring bins are put together before the test). A probability is that of a larger difference by chance (Hotelling's test, which allows for the finite number of mocks). There are many of them, so a few small ones mean nothing.
"""

import sys
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from astropy.table import Table
from scipy.stats import f as F
import surveys
import census
from surveys import CAPS

SLICES = {
    'SDSS': (0.02, 0.106),
    'BGS20': (0.02, 0.24),
    'BGS': (0.1, 0.4),
    'BOSS1': (0.2, 0.5),
    'BOSS2': (0.5, 0.75),
    'LRG1': (0.4, 0.6),
    'LRG2': (0.6, 0.8),
    'LRG+ELG': (0.8, 1.1),
}
KINDS = ('large', 'small', 'vide')
MOCKS = {
    'abacus': range(25),
    'ez': range(1, 101),
    'patchy': range(1, 101),
    'r00': [10 * p + v for p in range(10) for v in range(4)],
}
AGAINST = os.environ.get('AGAINST')
GROUPS = {
    'large': (0, 3, 5, 9),
    'small': (0, 1, 3, 9),
    'vide': (0, 1, 4, 9),
}  # small, middle and big voids, as rows of the stacks
EDGES = np.geomspace(10, 160, 29)
RATIO = np.linspace(0.1, 0.9, 9)
R = (np.arange(50) + 0.5) * 3
L2 = 1.5 * ((np.arange(20) + 0.5) / 20) ** 2 - 0.5
FAR = (R > 60) & (R < 120)
zbins = lambda n: np.flatnonzero(
    (census.ZBIN[:-1] > SLICES[n][0] - 0.001) & (census.ZBIN[1:] < SLICES[n][1] + 0.001)
)


def one(job):
    """all numbers of one slice of one survey or mock and one finder. Densities are per (Gpc/h)^3 of the volume in which a void counts as clear"""
    folder, w, i, n, kind = job
    d = folder + ('/catalogs' if w == 'real' else '/mocks/%s/%04d' % (w, i))
    caps = [c for c in CAPS if os.path.exists(d + '/%s_%s_%s.npz' % (n, c, kind))]
    f = folder + '/census/%s/%04d.npz' % (w, i)
    if not caps or not os.path.exists(f):
        return None
    C = np.load(f)
    caps = [c for c in caps if '%s_%s_room' % (n, c) in C.files]
    T = [Table.read(d + '/%s_%s_%s.fits' % (n, c, kind)) for c in caps]
    ok = [np.asarray(t['clear']) for t in T]
    s = T[0].meta['SPACING']
    get = lambda k: np.concatenate([np.asarray(t[k], 'f8')[q] for t, q in zip(T, ok)])
    room = sum(C['%s_%s_room' % (n, c)] for c in caps) / 1e9
    ra, dec, z = get('ra'), get('dec'), get('z')
    at = np.where((ra > 80) & (ra < 300), surveys.north(ra, dec) * 1, 2)
    size = get('r_vide' if kind == 'vide' else 'r_half')
    q = dict(
        count=[len(z)],
        number=[len(z) / room.sum()],
        sky=np.bincount(at, minlength=3) / np.maximum(room.sum(1), 1e-9),
        redshift=(np.histogram(z, census.ZBIN)[0] / np.maximum(room.sum(0), 1e-9))[zbins(n)],
        sizes=np.histogram(size, EDGES)[0] / room.sum(),
        median=[np.nanmedian(size)],
        inside=[get('w20').sum() / get('e20').sum()],
        none=[(get('n20') == 0).mean()],
        spacing=[s],
        room=[room.sum()],
    )
    if 'p_empty' in T[0].colnames:
        p = get('p_empty')
        q.update(empty=[np.nansum(p) / room.sum()], share=[np.nanmean(p)])
    S = [np.load(d + '/%s_%s_%s.npz' % (n, c, kind)) for c in caps]
    D, E, V, Z = (sum(x[k].astype('f8') for x in S) for k in ('D', 'R', 'voids', 'size'))
    g = GROUPS[kind]
    both = lambda a: np.stack([a[u:v].sum(0) for u, v in zip(g[:-1], g[1:])])
    q['classes'] = D.sum(2) / np.maximum(E.sum(2), 1e-9)
    q['class_count'], q['class_size'] = V, Z / np.maximum(V, 1) * s
    q['group_count'], q['group_size'] = (
        both(V[:, None])[:, 0],
        both(Z[:, None])[:, 0] / np.maximum(both(V[:, None])[:, 0], 1) * s,
    )
    D, E = both(D), both(E)
    q['profile'] = D.sum(2) / np.maximum(E.sum(2), 1e-9)
    q['squash'] = (5 * L2 * (D / np.maximum(E, 1e-9) - 1)).mean(2)
    if kind != 'vide':
        H = np.concatenate([C['%s_%s_%s_shape' % (n, c, kind)] for c in caps]).astype('f8')
        H = H[H[:, 0] > 0]
        a = np.sqrt(H[:, 0] / H[:, 2])
        q.update(
            shape=np.histogram(a, RATIO)[0] / len(a),
            axes=[
                a.mean(),
                np.sqrt(H[:, 0] / H[:, 1]).mean(),
                H[:, 3].mean(),
                H[:, 4].mean(),
                H[:, 5].mean() / H[:, :3].mean(),
            ],
        )
    if kind == 'large' and n not in ('SDSS', 'BGS20'):
        e = np.concatenate([C['%s_%s_even' % (n, c)] for c in caps])
        r = sum(C['%s_%s_even_room' % (n, c)] for c in caps).sum(0) / 1e9
        e = e[e[:, 3] >= 0.9]
        b = np.digitize(e[:, 2], census.ZBIN) - 1
        k = zbins(n)
        q['even'] = np.bincount(b, minlength=len(r))[k] / np.maximum(r[k], 1e-9) / (e[:, 0].max() + 1)
        q['even_size'] = np.array([np.nanmedian(e[b == j, 4]) if (b == j).sum() > 5 else np.nan for j in k])
    f = folder + '/fields/%s/%04d.npz' % (w, i)
    if os.path.exists(f):
        G = np.load(f)
        c2 = [c for c in caps if '%s_%s_pairs00' % (n, c) in G]
        x = sum(G['%s_%s_pairs00' % (n, c)] for c in c2) / sum(G['%s_%s_expected00' % (n, c)] for c in c2)
        q['galaxies'] = np.interp(R, np.arange(2.5, 150, 5), np.nan_to_num(x))
    return {k: np.asarray(v, 'f8') for k, v in q.items()}


def chance(d, mean, many, M):
    """probability of a larger difference, for the mean of this many mocks and the scatter of the sample M"""
    d, mean, M = np.atleast_1d(d), np.atleast_1d(mean), M.reshape(len(M), -1)
    n, p = M.shape
    if n < 1.5 * p + 5:
        return np.nan
    e = d - mean
    T2 = e @ np.linalg.solve(np.atleast_2d(np.cov(M.T)), e) / (1 + 1 / many)
    return F.sf(T2 * (n - p) / (p * (n - 1)), p, n - p)


def fewer(a, most):
    """the last axis in groups of neighbours, so that at most this many numbers are left"""
    k = -(-a.shape[-1] // most)
    return a if k < 2 else np.stack([a[..., i : i + k].mean(-1) for i in range(0, a.shape[-1], k)], -1)


def pull(x, m):
    """how strongly voids cluster with galaxies at 60 to 120 Mpc/h, in units of the galaxies with themselves: x over the shape m"""
    return (x[..., FAR] * m[FAR] * R[FAR] ** 2).sum(-1) / (m[FAR] ** 2 * R[FAR] ** 2).sum()


if __name__ == '__main__':
    folder = sys.argv[1]
    keep = {}
    few = lambda a: ' '.join('%.3g' % x for x in np.atleast_1d(a))
    clu = dict(np.load(folder + '/cluster.npz')) if os.path.exists(folder + '/cluster.npz') else {}
    with ProcessPoolExecutor(min(64, os.cpu_count() // 2)) as ex:
        for n in SLICES:
            sets = (
                ('abacus',)
                if n in ('SDSS', 'BGS20')
                else ('patchy',) if n.startswith('BOSS') else ('abacus', 'ez')
            )
            for kind in KINDS:
                if AGAINST:
                    sets = (AGAINST, sets[-1])
                d = one((folder, 'real', 0, n, kind))
                M = {}
                if d is None:
                    continue
                for w in sets:
                    q = [x for x in ex.map(one, [(folder, w, i, n, kind) for i in MOCKS[w]]) if x]
                    M[w] = {k: np.array([x[k] for x in q if k in x]) for k in d if k in q[0]}
                    M[w]['many'] = len(q)
                print(
                    '=== %s, %s: %d voids clear of the edges, %.1f per (Gpc/h)^3 in %.3f (Gpc/h)^3, median size %.1f Mpc/h, spacing %.1f'
                    % (n, kind, d['count'][0], d['number'][0], d['room'][0], d['median'][0], d['spacing'][0])
                    + ''.join(', %d %s' % (M[w]['many'], w) for w in M)
                )
                a, b = (sets[0], sets[-1]) if sets else (None, None)
                if a and 'galaxies' in d:  # the pull on galaxies needs the galaxies' own clustering
                    m = M[a]['galaxies'].mean(0)
                    for q in [d] + [M[w] for w in sets]:
                        g = q['galaxies']
                        c = q['classes'][: len(g)] if g.ndim > 1 else q['classes']
                        p = q['profile'][: len(g)] if g.ndim > 1 else q['profile']
                        q['bias'] = pull(c - 1, m) / pull(g, m)[..., None]
                        q['bias_group'] = pull(p - 1, m) / pull(g, m)[..., None]
                keep.update({'%s|%s|real|%s' % (n, kind, k): v for k, v in d.items()})
                for w in sets:
                    keep.update(
                        {
                            '%s|%s|%s|%s|%s' % (n, kind, w, k, t): f(v, 0)
                            for k, v in M[w].items()
                            if k != 'many'
                            for t, f in (
                                ('mean', np.nanmean),
                                ('std', lambda x, ax: np.nanstd(x, ax, ddof=1)),
                            )
                        }
                    )

                def line(tag, k, at=slice(None), test=True):
                    x, m, v = (
                        d[k][at].ravel(),
                        M[a][k][(slice(None),) + (at if isinstance(at, tuple) else (at,))],
                        M[b][k][(slice(None),) + (at if isinstance(at, tuple) else (at,))],
                    )
                    m, v = m.reshape(len(m), -1), v.reshape(len(v), -1)
                    good = (v.std(0) > 0) & np.isfinite(x) & np.isfinite(m).all(0) & np.isfinite(v).all(0)
                    x, m, v = x[good], m[:, good], v[:, good]
                    if len(v) < 1.5 * len(x) + 5:
                        x, m, v = (fewer(q, 6) for q in (x, m, v))
                    mean, sd = m.mean(0), v.std(0, ddof=1)
                    p = chance(x, mean, 10 if a == 'r00' else len(m), v) if test else np.nan
                    keep['%s|%s|chance|%s' % (n, kind, tag)] = np.array([p, len(x)])
                    print(
                        '  %-34s real %s | mocks %s | difference in units of the scatter %s | probability %.4f'
                        % (
                            tag,
                            few(x[:12]),
                            few(mean[:12]),
                            ' '.join('%+.1f' % q for q in ((x - mean) / sd)[:12]),
                            p,
                        )
                        + (
                            ' | scatter of %s over %s %.2f'
                            % (
                                dict(abacus='AbacusSummit', r00='our surveys').get(a, a),
                                dict(ez='EZmocks', patchy='BOSS\'s mocks', abacus='AbacusSummit')[b],
                                np.median(m.std(0, ddof=1) / sd),
                            )
                            if a != b
                            else ''
                        )
                    )

                many = M[a]['sizes'].mean(0) * d['room'][0] > 12
                line('number', 'number')
                line('truly empty ones per volume', 'empty')
                line('share of truly empty', 'share')
                line('three parts of the sky', 'sky')
                line('with redshift', 'redshift')
                line('sizes', 'sizes', many)
                line('median size', 'median')
                line('density within 20', 'inside')
                for g, t in enumerate(('small', 'middle', 'big')):
                    if d['group_count'][g] < 30:
                        continue
                    line(
                        'profile of %s ones (%d, %.0f Mpc/h)' % (t, d['group_count'][g], d['group_size'][g]),
                        'profile',
                        (g, slice(1, 41, 3)),
                    )
                    line('  their squash', 'squash', (g, slice(3, 30, 3)))
                line('pull on galaxies, by size', 'bias_group', test=True)
                if 'shape' in d:
                    line('short over long axis', 'shape', d['shape'] > 0.01)
                    line('axes and direction', 'axes')
                if 'even' in d:
                    line('at one density, with redshift', 'even')
                    line('  their median size', 'even_size')
                c = '%s|%s|%s'
                A, B = clu.get(c % (a, n, kind)), clu.get(c % (b, n, kind))
                if A is not None and B is not None:
                    j = slice(2, 13)
                    x = B[0]
                    for l, t in enumerate(('voids with voids, 20 to 130', '  along and across')):
                        m, v = A[1:, l, j], B[1:, l, j]
                        p = chance(x[l, j], m.mean(0), len(m), v)
                        keep['%s|%s|chance|%s' % (n, kind, t)] = np.array([p, 11])
                        keep['%s|%s|voids%d' % (n, kind, l)] = np.stack(
                            [x[l], A[1:, l].mean(0), B[1:, l].std(0, ddof=1)]
                        )
                        print(
                            '  %-34s real %s | mocks %s | difference %s | probability %.4f'
                            % (
                                t,
                                few(x[l, j]),
                                few(m.mean(0)),
                                ' '.join('%+.1f' % q for q in (x[l, j] - m.mean(0)) / v.std(0, ddof=1)),
                                p,
                            )
                        )
                sys.stdout.flush()
    np.savez_compressed(
        folder + '/results%s.npz' % ('_' + AGAINST if AGAINST else ''),
        edges=EDGES,
        zbin=census.ZBIN,
        r=R,
        **keep,
    )
