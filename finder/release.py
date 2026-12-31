"""The finished catalogs: one file per finder for the real surveys and for each mock, all samples and both caps together, with everything a user needs in the file.

    python release.py real /data                 -> /data/v1.0/real/large.fits, small.fits, vide.fits, confirmed.fits, profiles_large.fits ..., stacks.npz, and maps/ with what each survey has seen
    python release.py mocks ez 1 100 /data [n]   -> /data/v1.2/mocks/ez/0001_large.fits ... and 0001_stacks.npz, n at a time
    python release.py changed /data [n]          -> /data/v1.2/mocks/changed/abacus-slow/0000_stacks.npz ...: the stacks from the mocks with one thing changed
    FLAT=64 python release.py real|mocks|changed ...   the second set, from the flat maps of the cosmology (job.py): lists and stacks, no profiles, and most mocks with the needed columns only (full)   -> /data/v1.2/flat/...
    python release.py check /data                every file again: are the columns consistent, does anything stand out?
    python release.py sums /data                 checksums

The columns are explained in README.md, next to the files (docs/catalog.md here). Version 1.0 had other surveys of our own (c000 of universes.py, called halos there), from which the chance of BOSS and BGS20 was learned.
"""

import os
import sys
import glob
import hashlib
import numpy as np
from astropy.table import Table, vstack
from scipy.spatial import cKDTree
import surveys
import stats
import voids
import pairs
from surveys import CAPS
from growth import own

VERSION = '1.2'
CALLED = {'c000': 'halos'}
SHORT = ('sample', 'cap', 'id', 'ra', 'dec', 'z', 'depth', 'r_half', 'cover', 'clear', 'p_empty', 'empty')
PART = '/flat' if os.environ.get('FLAT') else ''
KINDS = ('large', 'small', 'vide')
ORDER = ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'BOSS2', 'LRG1', 'LRG2', 'LRG+ELG')
MOCK = ORDER + (
    'BOSSN',
)  # BOSSN: the N-series mocks of BOSS (nseries.py), z = 0.43 to 0.7. No simulated survey with known matter looks like them, so their voids have no p_empty
UNITS = dict(
    ra='deg',
    dec='deg',
    x_mpch='Mpc/h',
    y_mpch='Mpc/h',
    z_mpch='Mpc/h',
    sigma='Mpc/h',
    spacing='Mpc/h',
    r_core='Mpc/h',
    r_zone='Mpc/h',
    r_half='Mpc/h',
    r_vide='Mpc/h',
)
WHAT = dict(
    name='sample, cap, finder and number',
    sample='sample of galaxies and slice of redshift',
    cap='north or south of the Milky Way',
    id='number in its sample and cap, largest first',
    ra='right ascension of the centre',
    dec='declination of the centre',
    z='redshift of the centre',
    x_mpch='comoving, flat universe with matter density 0.3152',
    y_mpch='',
    z_mpch='',
    spacing='mean distance between galaxies of the sample',
    sigma='smoothing length',
    depth='smoothed galaxy contrast at the centre',
    curve1='rise of ln(density) along the long axis, per sigma^2',
    curve2='the same, middle axis',
    curve3='the same, short axis',
    mu1='|cos| of the angle between the long axis and the line of sight',
    mu2='the same, middle axis',
    mu3='the same, short axis',
    r_core='sphere as large as the valley below the mean density',
    r_zone='sphere as large as the whole valley',
    r_half='sphere with half the expected number of galaxies',
    cover='share of a sphere of two spacings inside the survey',
    cover20='the same, 20 Mpc/h',
    cover30='the same, 30 Mpc/h',
    clear='clear of the edges: cover at least 0.9',
    p_empty='chance of being truly empty',
    r_vide='radius by VIDE',
    vide_edge='edge flag by VIDE, 0 is clean',
    vide_galaxies='galaxies in the void',
    vide_contrast='rim against lowest point',
    vide_central='density in the middle',
    vide_ellipticity='ellipticity by VIDE',
    in_large='row of the same void in large.fits, -1 if none',
    in_small='row of the same void in small.fits, -1 if none',
    in_vide='row of the same void in vide.fits, -1 if none',
    twin='another survey sees it too: 1 yes, 0 no, -1 not tested',
    primary='no better sample covers this place: with these each place counts once',
    empty='truly empty in the simulation',
    long_x='direction of the long axis, unit vector, no sign',
    short_x='direction of the short axis, unit vector, no sign',
)
for r in (10, 16, 20, 30, 44):
    WHAT.update(
        {
            'n%d' % r: 'galaxies within %d Mpc/h' % r,
            'w%d' % r: 'their weights',
            'e%d' % r: 'number expected there',
        }
    )
for r in (10, 20, 30):
    WHAT.update(
        {
            'delta%d' % r: 'true contrast of the matter within %d Mpc/h' % r,
            'rank%d' % r: 'share of all places with less matter within %d Mpc/h' % r,
        }
    )


def xyz(t):
    return np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1)


def full(which):
    return which in ('abacus', 'r00') + (
        () if PART else ('ez', 'patchy', 'noise', 'thin', 'cut')
    )  # the sets of mocks whose lists keep all columns. The others only tell what a recipe, a universe or lost fibres change


def near(n):
    return 10 if n in ('SDSS', 'BGS20') else 20  # as in truth.py


# which sample is the best map of a place, best first: one order for the two dense samples nearby, one for the others, whose galaxies are 15 to 19 Mpc/h apart
BEST = (('SDSS', 0.02, 0.106), ('BGS20', 0.02, 0.24)), (
    ('BOSS1', 0.2, 0.5),
    ('BOSS2', 0.5, 0.65),
    ('BGS', 0.1, 0.4),
    ('LRG1', 0.4, 0.6),
    ('LRG2', 0.6, 0.8),
    ('LRG+ELG', 0.8, 1.1),
    ('BOSS2', 0.65, 0.75),
)


def primary(t, folder):
    """true where no better sample would call the same place clear of the edges"""
    s, cap = (np.asarray(t[a]).astype(str) for a in ('sample', 'cap'))
    z = np.asarray(t['z'])
    x = xyz(t)
    out = np.ones(len(t), bool)
    for order in BEST:
        for m, (n, a, b) in enumerate(order):
            for c in CAPS:
                k = np.flatnonzero((s == n) & (cap == c) & (z >= a) & (z <= b))
                for q, u, v in order[:m]:
                    j = k[(z[k] >= u) & (z[k] < v)]
                    if len(j) and q != n:
                        p = surveys.load(q, c, folder, step=0)
                        out[j[p.outline.cover(x[j], 2 * p.spacing) >= 0.9]] = False
    return out


def axes(t, folder):
    """the directions of the long and the short axis of every void, as unit vectors in the frame of x, y and z"""
    s, cap = (np.asarray(t[a]).astype(str) for a in ('sample', 'cap'))
    out = np.zeros((len(t), 3, 3), 'f4')
    for n in ORDER:
        for c in CAPS:
            k = np.flatnonzero((s == n) & (cap == c))
            if len(k):
                p = surveys.load(n, c, folder)
                out[k] = voids.Sample(p.g, p.r, p.wg, p.wr, p.outline).shape(
                    xyz(t[k]),
                    float(t['sigma'][k[0]]),
                    np.stack([np.asarray(t['curve%d' % i][k], 'f8') for i in (1, 2, 3)], 1),
                )[1]
    for a, i in (('long', 0), ('short', 2)):
        for b, w in enumerate('xyz'):
            t['%s_%s' % (a, w)] = out[:, i, b]


def merge(src, names, truth=None, tests=None):
    """the lists of one survey or mock, one table for each finder. truth: truth.npz of an AbacusSummit mock. tests: folder with the pairs of the real surveys"""
    out = {}
    for k in KINDS:
        T = []
        for n in names:
            for c in CAPS:
                f = src + '/%s_%s_%s.fits' % (n, c, k)
                if not os.path.exists(f):
                    continue
                t = Table.read(f)
                s = t.meta['SPACING']
                t.meta.clear()
                m = len(t)
                if not m:
                    continue
                t.add_column(
                    np.array(['%s-%s-%s%05d' % (n, c[0], k[0].upper(), i) for i in t['id']], 'S20'), 0, 'name'
                )
                t.add_column(np.full(m, n, 'S8'), 1, 'sample')
                t.add_column(np.full(m, c, 'S3'), 2, 'cap')
                t.add_column(np.full(m, s, 'f4'), t.colnames.index('z_mpch') + 1, 'spacing')
                if truth is not None:
                    for q in ('delta', 'rank'):
                        for r in (10, 20, 30):
                            key = '%s_%s_%s_%s%d' % (n, c, k, q, r)
                            t['%s%d' % (q, r)] = truth[key] if key in truth else np.full(m, np.nan, 'f4')
                    t['empty'] = np.asarray(t['rank%d' % near(n)]) < 0.1
                T.append(t)
        if T:
            out[k] = vstack(T, metadata_conflicts='silent')
    for (
        a
    ) in (
        out
    ):  # the same void in the other lists: the nearest centre of the same sample, within one galaxy spacing
        for b in out:
            if a == b:
                continue
            j = np.full(len(out[a]), -1, 'i4')
            for n in names:
                u, v = (np.flatnonzero(np.asarray(out[q]['sample']).astype(str) == n) for q in (a, b))
                if len(u) and len(v):
                    d, i = cKDTree(xyz(out[b][v])).query(xyz(out[a][u]))
                    j[u] = np.where(d < np.asarray(out[a]['spacing'][u]), v[i], -1)
            out[a]['in_' + b] = j
    return out


def dress(t, k, tag):
    """units and comments"""
    for c in t.colnames:
        t[c].unit = UNITS.get(c)
        t[c].description = WHAT.get(c, '')
    t.meta.update(
        CATALOG='cosmic-voids', VERSION=VERSION, FINDER=k, SOURCE=tag, OMEGAM=surveys.OM, NVOIDS=len(t)
    )
    return t


def write(t, f):
    from astropy.io import fits

    h = fits.table_to_hdu(t)
    for i, c in enumerate(t.colnames):
        if WHAT.get(c):
            h.header['TCOMM%d' % (i + 1)] = WHAT[c]
    h.header['EXTNAME'] = 'VOIDS'
    os.makedirs(os.path.dirname(f), exist_ok=True)
    h.writeto(f + '.tmp', overwrite=True)
    os.replace(f + '.tmp', f)


def twins(t, folder):
    """for the large voids of the real surveys: do two surveys see the void? From the pair test (pairs.py), which compares two samples without common galaxies on the same sky, with one smoothing length"""
    x = xyz(t)
    s = np.asarray(t['sample']).astype(str)
    cap = np.asarray(t['cap']).astype(str)
    out = np.full(len(t), -1, 'i2')
    R = []
    for pair, own in (
        ('close', ((), {'SDSS'})),
        ('near', ({'BGS'}, {'BOSS1'})),
        ('middle', ({'LRG1', 'LRG2'}, {'BOSS1', 'BOSS2'})),
        ('far', ({'LRG+ELG'}, {'LRG+ELG'})),
    ):
        for c in CAPS:
            f = folder + '/pairs/real/%s_%s.npz' % (pair, c)
            if not os.path.exists(f):
                continue
            q = np.load(f)
            reach, sig = pairs.NEAR.get(pair, 15.0), pairs.SIGMA.get(pair, 19.0)
            d, j = cKDTree(q['x1']).query(q['x0'])
            e, i = cKDTree(q['x0']).query(q['x1'])
            ok = (d < reach) & (i[j] == np.arange(len(j)))
            for n, hit in ((0, d < reach), (1, e < reach)):
                k = np.flatnonzero(np.isin(s, list(own[n])) & (cap == c))
                if not len(k):
                    continue
                r, m = cKDTree(q['x%d' % n]).query(x[k])
                same = r < 0.5 * sig
                out[k[same]] = np.maximum(out[k[same]], hit[m[same]].astype('i2'))
            ra, dec, z = surveys.sky((q['x0'][ok] + q['x1'][j[ok]]) / 2)
            p = Table(
                dict(
                    pair=np.full(ok.sum(), pair, 'S6'),
                    cap=np.full(ok.sum(), c, 'S3'),
                    ra=ra,
                    dec=dec,
                    z=z,
                    apart=d[ok].astype('f4'),
                )
            )
            a, b = pairs.PAIRS[pair][:2]
            p['first'] = np.full(len(p), a, 'S6')
            p['second'] = np.full(len(p), b, 'S6')
            p['clear'] = q['clear0'][ok] & q['clear1'][j[ok]]
            for n, l in ((0, ok), (1, j[ok])):
                for w in ('w20', 'e20', 'r_half'):
                    p['%s_%d' % (w, n + 1)] = q[w + str(n)][l].astype('f4')
            R.append(p)
    return out, vstack(R, metadata_conflicts='silent')


def profiles(folder, t, dr=2.0, n=50):
    """galaxies and expected galaxies in shells of 2 Mpc/h around every void, in the order of the table"""
    D, E = (np.zeros((len(t), n), 'f4') for _ in range(2))
    s = np.asarray(t['sample']).astype(str)
    cap = np.asarray(t['cap']).astype(str)
    for a in ORDER:
        for c in CAPS:
            k = np.flatnonzero((s == a) & (cap == c))
            if len(k):
                p = surveys.load(a, c, folder)
                x = xyz(t[k])
                D[k] = voids.profile(x, p.g, p.wg, dr, n)
                E[k] = voids.profile(x, p.r, p.wr, dr, n)
    return D, E


def stacks(src, names):
    out = {}
    for n in names:
        for c in CAPS:
            for k in KINDS:
                f = src + '/%s_%s_%s.npz' % (n, c, k)
                if os.path.exists(f):
                    out.update({'%s_%s_%s_%s' % (n, c, k, q): v for q, v in np.load(f).items()})
    return out


def real(folder):
    from astropy.io import fits

    out = folder + '/v%s%s/real' % (VERSION, PART)
    T = merge(surveys.home(folder) + '/catalogs', ORDER)
    os.makedirs(out, exist_ok=True)
    if PART:  # the lists of the flat maps: no profiles, no maps
        for k, t in T.items():
            t['primary'] = primary(t, folder)
            axes(t, folder)
            write(dress(t, k, 'real surveys, flat maps'), out + '/%s.fits' % k)
            print(k, len(t), 'voids', flush=True)
        np.savez_compressed(
            out + '/stacks.npz',
            sizes=stats.SIZES,
            dr=stats.DR,
            **stacks(surveys.home(folder) + '/catalogs', ORDER),
        )
        return
    T['large']['twin'], both = twins(T['large'], folder)
    write(dress(both, 'pairs', 'real surveys'), out + '/confirmed.fits')
    for k, t in T.items():
        t['primary'] = primary(t, folder)
        if 'sigma' in t.colnames:
            axes(t, folder)
        write(dress(t, k, 'real surveys'), out + '/%s.fits' % k)
        D, E = profiles(folder, t)
        h = fits.HDUList(
            [fits.PrimaryHDU(), fits.ImageHDU(D, name='GALAXIES'), fits.ImageHDU(E, name='EXPECTED')]
        )
        h[0].header.update(
            CATALOG='cosmic-voids',
            VERSION=VERSION,
            FINDER=k,
            SHELL=(2.0, 'width of a shell in Mpc/h; one row per void'),
        )
        h.writeto(out + '/profiles_%s.fits' % k, overwrite=True)
        print(k, len(t), 'voids', flush=True)
    np.savez_compressed(
        out + '/stacks.npz', sizes=stats.SIZES, dr=stats.DR, **stacks(folder + '/catalogs', ORDER)
    )
    os.makedirs(folder + '/v%s/maps' % VERSION, exist_ok=True)
    d = np.arange(2.5, 3600, 5.0)
    for (
        n
    ) in (
        ORDER
    ):  # what each survey has seen: the outline, and the density of galaxies expected at each distance and place
        for c in CAPS:
            p = surveys.load(n, c, folder, 0.0, 0)
            H = [
                fits.PrimaryHDU(),
                fits.BinTableHDU.from_columns(
                    [fits.Column('SEEN', 'L', array=p.outline.sky)], name='OUTLINE'
                ),
            ]
            H[1].header.update(
                PIXTYPE='HEALPIX',
                ORDERING='RING',
                NSIDE=p.outline.nside,
                COORDSYS='C',
                RMIN=p.outline.r0,
                RMAX=p.outline.r1,
                ZMIN=p.z0,
                ZMAX=p.z1,
                NGAL=p.n,
            )
            for g in surveys.SLICES[n][0]:
                s = np.load(folder + '/small/%s_%s.npz' % (g, c))
                H += [
                    fits.ImageHDU(
                        np.stack([s['place'] / np.median(s['place'][s['place'] > 0]), s['region']]).astype(
                            'f4'
                        ),
                        name='SKY_' + g,
                    ),
                    fits.ImageHDU(s['dens'], name='DENSITY_' + g),
                ]
                H[-1].header.update(BIN=(5.0, 'width in distance, Mpc/h; one row per region'))
            H[0].header.update(CATALOG='cosmic-voids', VERSION=VERSION, SAMPLE=n, CAP=c)
            fits.HDUList(H).writeto(folder + '/v%s/maps/%s_%s.fits' % (VERSION, n, c), overwrite=True)


def mock(job):
    which, i, folder = job
    home = surveys.home(folder)
    src = home + '/mocks/%s/%04d' % (which, i)
    f = home + '/mocks/%s/%04d/truth.npz' % ('abacus' if which == 'thin' else which, i)
    name = CALLED.get(which, which)
    out = folder + '/v%s%s/mocks/%s/%04d_' % (VERSION, PART, name, i)
    if not os.path.isdir(src):
        return '%s %d: no lists' % (which, i)
    T = merge(
        src,
        MOCK,
        dict(np.load(f)) if (which in ('abacus', 'thin') or own(which)) and os.path.exists(f) else None,
    )
    for k, t in T.items():
        if not full(which):
            t.keep_columns([c for c in SHORT if c in t.colnames])
        write(dress(t, k, '%s mock %d' % (name, i)), out + k + '.fits')
    np.savez_compressed(out + 'stacks.npz', **stacks(src, MOCK))
    return '%s %d: ' % (which, i) + ', '.join('%d %s' % (len(t), k) for k, t in T.items())


def changed(job):
    src, out = job
    os.makedirs(os.path.dirname(out), exist_ok=True)
    s = stacks(src, ORDER)
    if s:
        np.savez_compressed(out, **s)
    return len(s)


def inspect(f):
    """what is wrong with one file, and its numbers of voids"""
    t = Table.read(f)
    s = np.asarray(t['sample']).astype(str)
    bad = []
    if 'p_empty' not in t.colnames:
        bad += ['no chance of being truly empty'] * (set(s) != {'BOSSN'})
        t['p_empty'] = np.full(len(t), 0.5, 'f4')  # truth.py give
    if 'x_mpch' not in t.colnames:  # a short list
        bad += (
            [c for c in ('ra', 'dec', 'z', 'depth', 'cover', 'p_empty') if not np.isfinite(t[c]).all()]
            + ['chance outside 0 to 1'] * (not ((t['p_empty'] >= 0) & (t['p_empty'] <= 1)).all())
            + ['clear without cover']
            * (not (np.asarray(t['clear']) <= (np.asarray(t['cover']) >= 0.9)).all())
        )
        return (
            f,
            bad,
            {
                n: (
                    (s == n).sum(),
                    np.asarray(t['clear'])[s == n].sum(),
                    np.asarray(t['p_empty'], 'f8')[(s == n) & np.asarray(t['clear'])].mean(),
                )
                for n in np.unique(s)
            },
        )
    say = lambda ok, what: None if ok else bad.append(what)
    num = [
        c
        for c in t.colnames
        if t[c].dtype.kind == 'f'
        and c not in ('r_half', 'delta10', 'delta20', 'delta30', 'rank10', 'rank20', 'rank30')
    ]
    for c in num:
        say(np.isfinite(t[c]).all(), '%d without %s' % ((~np.isfinite(t[c])).sum(), c))
    ra, dec, z = surveys.sky(xyz(t))
    say(np.abs(z - t['z']).max() < 1e-6 and np.abs(dec - t['dec']).max() < 1e-6, 'sky and x, y, z differ')
    say(len(np.unique(t['name'])) == len(t), 'names twice')
    for n in np.unique(s):
        q = s == n
        say(
            (t['z'][q] >= surveys.SLICES[n][1] - 1e-9).all()
            and (t['z'][q] <= surveys.SLICES[n][2] + 1e-9).all(),
            n + ' outside its slice',
        )
        d = cKDTree(xyz(t[q])).query(xyz(t[q]), 2)[0][:, 1] if q.sum() > 1 else np.array([9e9])
        say(
            'vide_edge' in t.colnames or d.min() > 0.3 * t['sigma'][q][0] * 0.999,
            n + ' has the same void twice',
        )
    say((np.asarray(t['clear']) <= (np.asarray(t['cover']) >= 0.9)).all(), 'clear without cover')
    say(((t['p_empty'] >= 0) & (t['p_empty'] <= 1)).all(), 'chance outside 0 to 1')
    say(
        all(
            (np.asarray(t[a]) <= np.asarray(t[b]) + 1e-3).all()
            for a, b in (('n10', 'n16'), ('n16', 'n20'), ('n20', 'n30'), ('n30', 'n44'))
        ),
        'counts fall with radius',
    )
    if 'mu1' in t.colnames:
        say(np.abs(sum(np.asarray(t['mu%d' % a], 'f8') ** 2 for a in (1, 2, 3)) - 1).max() < 1e-4, 'axes')
        say((t['depth'] < 0).all(), 'depth above zero')
    if 'long_x' in t.colnames:
        x = xyz(t)
        x /= np.sqrt((x**2).sum(1))[:, None]
        for a, i in (('long', 1), ('short', 3)):
            u = np.stack([np.asarray(t['%s_%s' % (a, w)], 'f8') for w in 'xyz'], 1)
            say(np.abs((u**2).sum(1) - 1).max() < 1e-4, a + ' axis is no unit vector')
            say(
                np.abs(np.abs((u * x).sum(1)) - t['mu%d' % i]).max() < 0.02,
                a
                + ' axis and mu%d differ by up to %.3f'
                % (i, np.abs(np.abs((u * x).sum(1)) - t['mu%d' % i]).max()),
            )
    return (
        f,
        bad,
        {
            n: (
                (s == n).sum(),
                np.asarray(t['clear'])[s == n].sum(),
                np.asarray(t['p_empty'], 'f8')[(s == n) & np.asarray(t['clear'])].mean(),
            )
            for n in np.unique(s)
        },
    )


def check(folder):
    from concurrent.futures import ProcessPoolExecutor

    F = sorted(
        f
        for f in glob.glob(folder + '/v%s%s/*/*.fits' % (VERSION, PART))
        + glob.glob(folder + '/v%s%s/mocks/*/*.fits' % (VERSION, PART))
        if f.split('_')[-1].split('/')[-1][:-5] in KINDS and 'profiles' not in f
    )
    S = {}
    with ProcessPoolExecutor(min(48, os.cpu_count() // 2)) as ex:
        for f, bad, N in ex.map(inspect, F, chunksize=8):
            if bad:
                print('PROBLEM', f, bad)
            w = f.split('/')[-2]
            k = f.split('_')[-1].split('/')[-1][:-5]
            for n, v in N.items():
                S.setdefault((n, k, w), []).append(v + (f,))
    print(len(F), 'files')
    for (n, k, w), v in sorted(
        S.items(), key=lambda q: (MOCK.index(q[0][0]), q[0][1], q[0][2] != 'real', q[0][2])
    ):
        a = np.array([q[:3] for q in v], 'f8')
        out = [
            q[3].split('/')[-1]
            for q, u in zip(v, a)
            if len(a) > 20 and np.abs((u - a.mean(0)) / a.std(0))[:2].max() > 5
        ]
        print(
            '%-8s %-5s %-7s %5d lists, voids %8.0f +- %5.0f, clear %8.0f +- %5.0f, mean chance %.3f'
            % (n, k, w, len(a), a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 1].std(), a[:, 2].mean())
            + ('   FAR FROM THE OTHERS: ' + ' '.join(out) if out else '')
        )


if __name__ == '__main__':
    job, folder = sys.argv[1], next(a for a in sys.argv if a.startswith('/') and a != sys.argv[0])
    if job == 'real':
        real(folder)
    if job == 'mocks':
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(int(sys.argv[6]) if len(sys.argv) > 6 else 16) as ex:
            for line in ex.map(
                mock, [(sys.argv[2], i, folder) for i in range(int(sys.argv[3]), int(sys.argv[4]) + 1)]
            ):
                print(line, flush=True)
    if job == 'changed':
        from concurrent.futures import ProcessPoolExecutor

        h = surveys.home(folder)
        D = [(d, *d.split('/')[-2:]) for d in glob.glob(h + '/mocks/*-*/*')] + [
            (d, d.split('/')[-2] + '+' + d.split('/')[-4][4:], d.split('/')[-1])
            for d in glob.glob(h + '/map-*/mocks/*/*')
        ]  # galaxies that move otherwise (-), and other maps of the same galaxies (+)
        D = [
            q
            for q in D
            if q[1].replace('+', '-').split('-')[0] in ('abacus', 'r00')
            and (
                q[1].split('-')[-1] in ('slow', 'fast', 'weak', 'hot', 'early')
                if '-' in q[1]
                else q[1].split('+')[-1] in ('flat', 'tall', 'near', 'wide')
            )
        ]
        J = [
            (d, folder + '/v%s%s/mocks/changed/%s/%s_stacks.npz' % (VERSION, PART, a, b))
            for d, a, b in sorted(D)
            if os.path.isdir(d)
        ]
        with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as ex:
            n = list(ex.map(changed, J, chunksize=4))
            print(len(J), 'mocks,', sum(n), 'arrays')
    if job == 'check':
        check(folder)
    if job == 'sums':
        r = folder + '/v' + VERSION
        F = sorted(
            f
            for f in glob.glob(r + '/**', recursive=True)
            if os.path.isfile(f) and not f.endswith('SHA256SUMS')
        )
        open(r + '/SHA256SUMS', 'w').write(
            ''.join(
                '%s  %s\n' % (hashlib.sha256(open(f, 'rb').read()).hexdigest(), os.path.relpath(f, r))
                for f in F
            )
        )
        print(len(F), 'files')
