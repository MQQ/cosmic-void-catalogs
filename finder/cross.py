"""Our voids against maps of the CMB: does the matter around them bend its light, and do they cool it, as much as in the simulations?

    python cross.py prepare /data                     the filters: what the voids of 20 of our own surveys do to the CMB maps of their own matter (skymaps.py)     -> /data/cross/expect.npz
    python cross.py mocks kappa /data                 the real maps at the places of the mocks' voids: the scatter, and the forecast. No real void is used
    python cross.py closed kappa /data                the whole measurement on mock voids and mock maps with noise: does it return 1?
    python cross.py recipes kappa /data               the same with the galaxies placed in their halos in other ways (r01 to r14 of recipes.py): how much the expected lensing depends on that     -> /data/cross/halos_kappa.npz
    python cross.py desi kappa /data                  a test on DESI's own mocks, with the lost fibres that ours don't have
    python cross.py fresh kappa /data /data/new       rule 5 of the test set (docs/test-set.md), once
    python cross.py real kappa /data                  the measurement
    python cross.py versions /data                    checks with other versions of the lensing maps, which should show nothing. First, for each of VERSIONS: LENS=act-curl cross.py mocks kappa /data, and real kappa
                                                      (MAP=smica: the cooling on another map of the CMB. LMIN=50: without the largest scales. Both with 100 instead of 400 mocks, and files of their own)
    python cross.py galaxies <work> /data             a check: the lensing at the galaxies themselves, over that in the simulations
    python cross.py normal act 40 <work> /data        how much of a known lensing comes out of the real maps: 40 simulations of the team that made the map (act, planck)     -> /data/cross/normal_act.npz

Around every void of one kind we expect a pattern on the sky, which the mocks tell us: their voids, found in redshift space with the same finder, stacked on the lensing (or temperature) map of their own simulation. The
real map is filtered so that this pattern stands out best from the noise (its transform divided by the power of the whole map), and read at each void. The mean over the voids, less the mean at the voids of
our own simulated surveys, which spread over the sky like the real ones but have nothing to do with the real map (reference), is compared with what the pattern would give: the amplitude A, 1 if the real voids do what the mocks' do.
The lists are those of the maps as the surveys give them, not of the flat ones: flat maps have lost all that is larger than a degree, where most of the cooling comes from (its error would be 2.6 times as large), and a false pattern in
a map of galaxies has nothing to do with the CMB (docs/final-method.md).
Maps: lensing from Planck PR4 (arXiv:2206.07773) and ACT DR6 (arXiv:2304.05203), temperature from Planck 2018 (Commander). The lensing maps show a little more (ACT, 1%) or less (Planck, 1% to 2%) lensing than there is.
How much comes from the teams' own simulations (normal) and goes into what we expect. NORMAL=no in the environment leaves it out, as in the results of 28 December 2026. The simulations' matter lies on a grid, which takes away 1% to 3% of the
lensing we expect, and more from the two nearest samples (grid). GRID=no leaves this out, as until version 1.1 of the catalogs.
"""

import os
import sys
import glob
import functools
import numpy as np
import healpy as hp
from astropy.table import Table
import surveys
import growth

NS, LMAX = 1024, 1200
RANGE = dict(planck=(40, 1200), act=(40, 1200), isw=(10, 200), smica=(10, 200))
MAPS = dict(kappa=tuple(os.environ.get('LENS', 'planck,act').split(',')), isw=(os.environ.get('MAP', 'isw'),))
SAMPLES = ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'BOSS2', 'LRG1', 'LRG2', 'LRG+ELG')
KINDS = ('large', 'small', 'vide')
CUTS = dict(
    kappa=(0, 0.3, 0.6, 0.8, 1.01), isw=(0, 1.01)
)  # classes by the chance of being truly empty. The cooling is too weak for classes: there each void counts with its chance
if 'LMIN' in os.environ:
    RANGE = {
        k: (int(os.environ['LMIN']), v[1]) for k, v in RANGE.items()
    }  # for tests. The ten simulations differ too much below l = 40 to say what lensing to expect there
TAG = {
    k: ('' if MAPS[k] in (('planck', 'act'), ('isw',)) else '-' + '+'.join(MAPS[k]))
    + ('-l' + os.environ['LMIN'] if 'LMIN' in os.environ else '')
    for k in MAPS
}  # other maps, or another range: other files
VERSIONS = {
    'act-curl': "ACT's map of the curl, which matter does not make",
    'act-diff_f150_f090': 'ACT at 150 less 90 GHz: only what stands in front of the CMB',
    'act-cibdeproj-less': 'ACT with the dust of distant galaxies taken out, less the usual map',
    'act-polonly-less': 'ACT from the polarization alone, less the usual map',
    'act-tonly-less': 'ACT from the temperature alone, less the usual map',
    'planck-PP-less': 'Planck from the polarization alone, less the usual map',
    'planck-TT-less': 'Planck from the temperature alone, less the usual map',
}


def root(name):
    return name.partition('-')[0]  # 'act-curl' is another version of 'act'


def named(folder, job, what):
    return folder + '/cross/%s_%s%s.npz' % (job, what, TAG[what])


def sky(name, folder):
    """alm of a real map in equatorial coordinates, and where it can be used"""
    f = folder + '/cross/sky_%s.npz' % name
    if not os.path.exists(f):
        raw = folder + '/raw/cmb/'
        os.makedirs(folder + '/cross', exist_ok=True)
        turn = hp.Rotator(coord='GC')
        if name.endswith('-less'):  # a version of a map less the map itself: should show no lensing
            (a, _, _), (b, _, _) = sky(name[:-5], folder), sky(root(name), folder)
            p, q = (np.load(folder + '/cross/sky_%s.npz' % x) for x in (name[:-5], root(name)))
            a = a - b
            m = (q['sky'] * p['sky']).astype('f8')
        elif root(name) == 'planck':
            a = hp.resize_alm(
                hp.read_alm(raw + 'PR4_variations/PR42018like_klm_dat_%s.fits' % (name[7:] or 'MV')).astype(
                    'c16'
                ),
                2048,
                2048,
                LMAX,
                LMAX,
            )
            m = hp.read_map(raw + 'PR4_variations/mask.fits.gz', dtype=np.float64)
            a = turn.rotate_alm(a)
            m = turn.rotate_map_pixel(hp.ud_grade(m, 512))
        elif root(name) == 'act':
            v = name[4:] or 'baseline'
            a = hp.read_alm(raw + 'maps/%s/kappa_alm_data_act_dr6_lensing_v1_%s.fits' % (v, v)).astype('c16')
            a = hp.resize_alm(a, hp.Alm.getlmax(len(a)), hp.Alm.getlmax(len(a)), LMAX, LMAX)
            m = hp.ud_grade(
                (
                    hp.read_map(
                        raw + 'maps/%s/mask_act_dr6_lensing_v1_healpix_nside_4096_%s.fits' % (v, v),
                        dtype=np.float32,
                    )
                    > 0.99
                ).astype('f8'),
                512,
            )
        elif name in ('isw', 'smica'):
            t = (
                hp.read_map(
                    raw
                    + dict(
                        isw='COM_CMB_IQU-commander_2048_R3.00_full.fits',
                        smica='COM_CMB_IQU-smica-nosz_2048_R3.00_full.fits',
                    )[name],
                    field=0,
                    dtype=np.float64,
                )
                * 1e6
            )
            m = hp.read_map(raw + 'COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits', dtype=np.float64)
            t = hp.remove_dipole(np.where(m > 0.5, t, hp.UNSEEN), bad=hp.UNSEEN)
            t = np.where(m > 0.5, t, 0)
            t = hp.ud_grade(t, 512)
            m = hp.ud_grade(m, 512)
            a = turn.rotate_alm(hp.map2alm(t, lmax=LMAX, iter=1))
            m = turn.rotate_map_pixel(m)
        use = hp.smoothing(m, np.radians(1.0))
        np.savez(
            f,
            alm=a.astype('c8'),
            use=use.astype('f4'),
            sky=m.astype('f4'),
            power=hp.alm2cl(np.nan_to_num(a)) / m.mean(),
        )
    q = np.load(f)
    return np.nan_to_num(q['alm'].astype('c16')), (q['use'] > 0.8) & (q['sky'] > 0.9), q['power']


# ---------------------------------------------------------------- how much of the lensing the maps show

ACT = 'https://portal.nersc.gov/project/act/dr6_lensing_v1/'
PLA = 'http://pla.esac.esa.int/pla/aio/product-action?COSMOLOGY.FILE_ID=COM_Lensing-SimMap%s_4096_R3.00.tar'


def fetch(name, some, work):
    """simulations of the team that made the map: the lensing that went in, and the map that came out. Planck's are those of its 2018 map, which was made the same way as ours (those of PR4 are not public)"""
    import urllib.request
    import tarfile
    import shutil
    import re
    from concurrent.futures import ThreadPoolExecutor

    def one(job):
        url, f = job
        if not os.path.exists(f):
            with urllib.request.urlopen(url, timeout=600) as r, open(f + '.tmp', 'wb') as o:
                shutil.copyfileobj(r, o, 1 << 22)
            os.rename(f + '.tmp', f)

    def several(job):
        url, like, tag = job
        f = lambda i: work + '/planck_%s_%04d.fits' % (tag, i)
        want = {i for i in range(30, 30 + some) if not os.path.exists(f(i))}

        def walk(t):
            for m in t:
                a = re.search(r'(\d+)_(\d+)\.tar$', m.name)
                q = re.search(like, m.name)
                if a and want & set(range(int(a.group(1)), int(a.group(2)) + 1)):  # an archive in the archive
                    with tarfile.open(fileobj=t.extractfile(m), mode='r|') as u:
                        walk(u)
                if q and int(q.group(1)) in want:
                    i = int(q.group(1))
                    with open(f(i) + '.tmp', 'wb') as o:
                        shutil.copyfileobj(t.extractfile(m), o, 1 << 22)
                    os.rename(f(i) + '.tmp', f(i))
                    want.discard(i)
                if not want:
                    return

        if want:
            with urllib.request.urlopen(url, timeout=600) as r, tarfile.open(fileobj=r, mode='r|') as t:
                walk(t)

    os.makedirs(work, exist_ok=True)
    if name == 'act':
        with ThreadPoolExecutor(6) as ex:
            list(
                ex.map(
                    one,
                    [
                        (ACT + p % i, work + '/act_%s_%04d.fits' % (t, i))
                        for i in range(1, some + 1)
                        for t, p in (
                            ('in', 'sim_inputs/kappa_alm/input_kappa_alm_sim_%04d.fits'),
                            (
                                'out',
                                'maps/baseline/simulations/kappa_alm_sim_act_dr6_lensing_v1_baseline_%04d.fits',
                            ),
                        )
                    ],
                )
            )
    else:
        with ThreadPoolExecutor(2) as ex:
            list(
                ex.map(
                    several,
                    [
                        (PLA % '', r'sim_klm_(\d+)\.fits$', 'out'),
                        (PLA % '-inputs', r'sky_klm_(\d+)\.fits$', 'in'),
                    ],
                )
            )


def ground(n, folder):
    """where a sample has galaxies"""
    kinds = surveys.SLICES[n][0]
    m = np.ones(12 * 512**2)
    for k in kinds:
        m *= (
            hp.ud_grade(
                np.sum(
                    [
                        (np.load(folder + '/small/%s_%s.npz' % (k, c))['place'] > 0).astype('f8')
                        for c in surveys.CAPS
                    ],
                    0,
                ),
                512,
            )
            > 0.5
        )
    return m


def seen(job):
    """for each sample: the spectrum of what came out with what went in, and of what went in, at the places of the sample"""
    name, i, folder, work = job
    l = np.arange(LMAX + 1)
    ok = ((l >= 30) & (l <= LMAX)).astype('f8')
    use = sky(name, folder)[1]
    M = []
    for t in ('in', 'out'):
        a = np.nan_to_num(hp.read_alm(work + '/%s_%s_%04d.fits' % (name, t, i)).astype('c16'))
        m = hp.Alm.getlmax(len(a))
        a = hp.resize_alm(a, m, m, LMAX, LMAX)
        a = hp.Rotator(coord='GC').rotate_alm(a) if name == 'planck' else a
        M.append(hp.alm2map(hp.almxfl(a, ok), 512, pol=False))
    out = []
    for n in SAMPLES:
        a, b = (hp.map2alm(x * ground(n, folder) * use, lmax=LMAX, iter=0) for x in M)
        out.append((hp.alm2cl(a, b), hp.alm2cl(a), hp.alm2cl(b)))
    print(name, i, 'done', flush=True)
    return np.array(out)


def normal(folder, name, some, work):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    fetch(name, some, work)
    ids = sorted(
        {int(f[-9:-5]) for f in glob.glob(work + '/%s_in_*.fits' % name)}
        & {int(f[-9:-5]) for f in glob.glob(work + '/%s_out_*.fits' % name)}
    )
    os.environ['NORMAL'] = 'no'
    F = Filter(name, folder)
    l = np.arange(LMAX + 1)
    out = {}
    with ProcessPoolExecutor(8, mp_context=get_context('spawn')) as ex:
        Q = np.array(list(ex.map(seen, [(name, i, folder, work) for i in ids])))
    for a, n in enumerate(SAMPLES):
        W = 0
        for k in KINDS[:2]:
            for j in range(len(CUTS['kappa']) - 1):
                f, e = F.shape(n, k, j)
                P = F.expect['%s_%s_%d_kappa' % (n, k, j)]
                N = F.expect['%s_%s_%d_kappa_number' % (n, k, j)].astype('f8')
                W = W + N.sum() * (2 * l + 1) * f * smooth((P * N[:, None]).sum(0) / max(N.sum(), 1)) / e
        C = Q[:, a, 0].sum(0) / Q[:, a, 1].sum(0)
        W = np.abs(W)
        one = lambda q: ((q[:, a, 0].sum(0) / q[:, a, 1].sum(0)) * W).sum() / W.sum()
        t = one(Q)
        s = np.std([one(Q[np.arange(len(Q)) % 10 != k]) for k in range(10)], ddof=1) * 9 / 10**0.5
        out[n] = np.array([t, s])
        print(
            '%-6s %-8s shows %.3f ± %.3f of the lensing | multipoles ' % (name, n, t, s)
            + ' '.join(
                '%d-%d %.3f' % (u, v, Q[:, a, 0, u:v].sum() / Q[:, a, 1, u:v].sum())
                for u, v in ((40, 70), (70, 120), (120, 200), (200, 350), (350, 600), (600, 1000))
            )
            + ' | %d simulations, sky %.2f' % (len(Q), (ground(n, folder) * F.use).mean()),
            flush=True,
        )
    np.savez(folder + '/cross/normal_%s.npz' % name, **out)


def lists(which, i, folder):
    return folder + '/catalogs' if which == 'real' else folder + '/mocks/%s/%04d' % (which, i)


def places(which, i, n, k, folder, what='kappa'):
    """the voids clear of the edges: unit vectors, class, weight and redshift"""
    v, c, z = [np.zeros((0, 3))], [np.zeros(0)], [np.zeros(0)]
    for cap in surveys.CAPS:
        f = lists(which, i, folder) + '/%s_%s_%s.fits' % (n, cap, k)
        if os.path.exists(f):
            t = Table.read(f)
            ok = np.asarray(t['clear'])
            x = np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1)[ok]
            v.append(x / np.sqrt((x**2).sum(1))[:, None])
            c.append(np.asarray(t['p_empty'], 'f8')[ok])
            z.append(np.asarray(t['z'], 'f8')[ok])
    p = np.concatenate(c)
    return (
        np.concatenate(v),
        np.digitize(p, CUTS[what]) - 1,
        np.ones(len(p)) if what == 'kappa' else p,
        np.concatenate(z),
    )


def smooth(p, w=0.12):
    """a running mean, wider at larger multipoles"""
    l = np.arange(len(p))
    c = np.r_[0, np.cumsum(p * (2 * l + 1.0))]
    n = np.r_[0, np.cumsum(2 * l + 1.0)]
    h = np.maximum((w * l).astype(int), 2)
    a, b = np.maximum(l - h, 0), np.minimum(l + h + 1, len(p))
    return (c[b] - c[a]) / (n[b] - n[a])


def pattern(v, alm, w=None):
    """the mean pattern around these places in a map: its transform P_l, so that the mean at a distance theta is the sum of (2l + 1) / 4 pi P_l P_l(cos theta)"""
    w = np.ones(len(v)) if w is None else w
    m = np.bincount(hp.vec2pix(NS, *v.T), w, 12 * NS**2) / hp.nside2pixarea(NS)
    return (
        4 * np.pi * hp.alm2cl(alm, hp.map2alm(m, lmax=LMAX, iter=0)) / w.sum()
        if len(v)
        else np.zeros(LMAX + 1)
    )


def unit(z, w):
    """what points that follow the matter do to the CMB in linear theory: the transforms of the mean lensing and of the mean change of temperature around them, for these redshifts and weights"""
    import skymaps as s

    h, e = np.histogram(z, np.arange(0, 1.2, 0.02), weights=w)
    ok = h > 0
    q, h = (e[:-1] + 0.01)[ok], h[ok] / h.sum()
    d = surveys.dist(q)
    k = (np.arange(LMAX + 1)[:, None] + 0.5) / d
    c = 2997.92458
    P = s.linear(k) * (s.growth(q) / s.growth(0)) ** 2 / d**2
    return (P * 1.5 * s.OM / c**2 * d * (1 - d / s.LAST) * (1 + q) * h).sum(1), (
        P * 3 * s.OM / c**3 * s.E(q) * (1 - s.rate(q)) * 2.7255e6 / k**2 * h
    ).sum(1)


def sim(n):
    return growth.ruler(
        n
    )  # the simulated surveys that say what to expect: our own (recipes.py), in ten simulations with two observers each


PH = dict(r00=10, c000=6)
MANY = (
    20 if growth.RULER == 'r00' else 10
)  # how many there are. Until 28 December 2026 DESI's ten mocks, and for BGS20 and BOSS ten surveys in six simulations (universes.py)


def num(n, j):
    p = PH.get(sim(n))
    return 10 * (j % p) + j // p if p else j  # the number of the j-th of them


def same(n, i, j):
    p = PH.get(sim(n), 99)
    return i % p == j % p  # are these two from the same simulation?


def own(i, folder, n, near=False, which=None):
    """the maps of the simulated survey i of the sample n, from all its matter, or from the matter near the sample only, which has less noise. All of it is the right one for the lensing: behind crowded parts of the sky DESI's
    distant galaxies got fewer fibres, so voids at z = 0.8 to 1.1 have too much matter in front of them, which takes away 14% of their lensing (lost). which: another set than the one that says what to expect
    """
    q = np.load(
        folder
        + '/skymaps/%s%03d.npz'
        % (
            'c000_' if growth.own(which or sim(n)) else 'slice' if near else 'ph',
            i % 100 if which == 'whole' else i,
        )
    )
    return {
        k: hp.almxfl(
            hp.map2alm(q[k + ('_' + n if near else '')].astype('f8'), lmax=LMAX, iter=1),
            1 / hp.pixwin(512, lmax=LMAX),
        )
        for k in ('kappa', 'isw')
    }


def ten(f, *a):
    """f(i, ...) for all of these surveys, ten at once"""
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(10) as ex:
        return list(ex.map(f, range(MANY), *[[x] * MANY for x in a]))


def spread(y):
    """mean and error over these surveys. Those from the same simulation count as one"""
    y = np.asarray(y)
    p = 10 if growth.RULER == 'r00' else len(y)
    z = np.array([y[k::p].mean(0) for k in range(p)])
    return z.mean(0), z.std(0, ddof=1) / p**0.5


def learn(i, folder):
    out = {}
    for n in SAMPLES:
        A = {'kappa': own(num(n, i), folder, n)['kappa'], 'isw': None}
        near = own(num(n, i), folder, n, True)['kappa']
        for k in KINDS:
            for m in A:
                v, c, w, z = places(sim(n), num(n, i), n, k, folder, m)
                for j in range(len(CUTS[m]) - 1):
                    t = '%s_%s_%d_%s' % (n, k, j, m)
                    o = c == j
                    out[t] = pattern(v[o], near if m == 'isw' else A[m], w[o])
                    out[t + '_number'] = w[o].sum()
                    out[t + '_unit'] = np.array(unit(z[o], w[o])) if o.any() else np.zeros((2, LMAX + 1))
    print(i, 'done', flush=True)
    return out


def lost(p, folder):
    """what lost fibres do to the pattern around DESI's voids: those of its mock p, less those of the same mock as if the fibres could reach every galaxy (four draws), on the map of the mock's own matter. Our own surveys lose no galaxies"""
    out = {}
    for n in growth.FIBRES:
        for m in ('kappa', 'isw'):
            a = own(p, folder, n, m == 'isw', 'abacus')['kappa']
            for k in KINDS[:2]:
                Q = [
                    places(w, i, n, k, folder, m)
                    for w, i in [('abacus', p)] + [('whole', p + 100 * d) for d in range(4)]
                    if os.path.isdir(lists(w, i, folder))
                ]
                for j in range(len(CUTS[m]) - 1):
                    P = [pattern(v[c == j], a, w[c == j]) for v, c, w, _ in Q]
                    out['%s_%s_%d_%s_lost' % (n, k, j, m)] = P[0] - np.mean(P[1:], 0)
    print('fibres', p, 'done', flush=True)
    return out


def prepare(folder):
    from concurrent.futures import ProcessPoolExecutor

    Q = ten(learn, folder)
    out = {k: np.array([q[k] for q in Q]) for k in Q[0]}
    if growth.RULER == 'r00':
        with ProcessPoolExecutor(10) as ex:
            Q = list(ex.map(lost, range(10), [folder] * 10))
            out |= {k: np.array([q[k] for q in Q]) for k in Q[0]}
    np.savez(folder + '/cross/expect.npz', **out)


FAR = {
    'SDSS': 209,
    'BGS20': 479,
    'BGS': 785,
    'BOSS1': 1007,
    'BOSS2': 1578,
    'LRG1': 1337,
    'LRG2': 1749,
    'LRG+ELG': 2213,
}  # distance of the large voids of the real surveys, Mpc/h (harmonic mean)


@functools.lru_cache(None)
def grid(n, h=5.0):
    """how much stronger the lensing and the cooling around the voids of a sample are, at each multipole, than the maps of our simulations show them. The matter lies on a grid of h Mpc/h (matter.py): every particle counts for the nearest cell, and
    skymaps.py interpolates between the cells, so that along each axis a wave k is weakened by sinc(k h / 2) cubed (here its mean over all directions). And own divides by the window of the pixels, although skymaps.py takes the matter at the middle of a
    pixel and not its mean, which gives back a little. The real maps have lost nothing to this. Found on 31 December 2026 (matter_grid.py)
    """
    if os.environ.get('GRID') == 'no':
        return np.ones(LMAX + 1)
    v = np.random.default_rng(1).normal(size=(400, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    k = (np.arange(LMAX + 1) + 0.5) / FAR[n]
    return hp.pixwin(512, lmax=LMAX) / np.where(
        k < 0.5, np.mean([np.prod(np.sinc(k[:, None] * u * h / 2 / np.pi) ** 3, 1) for u in v], 0), 1.0
    )


class Filter:
    """one real map (or the map of a mock), read at the voids of one sample, kind and class. mine: for maps of our simulations, which show all of the lensing, but have lost the same to their grid as what we expect"""

    def __init__(s, name, folder, mine=False):
        s.name = name
        s.folder = folder
        s.alm, s.use, s.power = sky(name, folder)
        s.expect = np.load(folder + '/cross/expect.npz')
        s.what = 'isw' if name in ('isw', 'smica') else 'kappa'
        s.maps = {}
        s.each = {}
        f = folder + '/cross/normal_%s.npz' % root(name)
        s.shows = (
            {n: float(v[0]) for n, v in np.load(f).items()}
            if os.path.exists(f) and os.environ.get('NORMAL') != 'no' and not mine
            else {}
        )
        s.mine = mine  # how much of the lensing this map shows (normal)

    def shape(s, n, k, j, leave=None, fibres=None):
        """filter F_l and expected value of the filtered map at a void. leave: without this mock. fibres: with what lost fibres do to it. The real surveys lost some, our own did not"""
        P, N = s.expect['%s_%s_%d_%s' % (n, k, j, s.what)], s.expect[
            '%s_%s_%d_%s_number' % (n, k, j, s.what)
        ].astype('f8')
        t = '%s_%s_%d_%s_lost' % (n, k, j, s.what)
        P = (
            P + s.expect[t][np.arange(len(P)) % len(s.expect[t])]
            if (leave is None if fibres is None else fibres) and t in s.expect.files
            else P
        )
        q = [i for i in range(len(P)) if N[i] and (leave is None or not same(n, i, leave))]
        l = np.arange(LMAX + 1)
        a, b = RANGE[root(s.name)]
        ok = (l >= a) & (l <= b)
        more = lambda x: (x * grid(n)).sum() / x.sum() if leave is None and not s.mine else 1.0
        if len(q) < 3:
            return np.zeros(LMAX + 1), 1.0  # too few voids of this class to say what to expect
        if s.what == 'isw':
            # ten simulations are too few to show the cooling itself. But the same matter bends the light, which stands out better: how the voids follow the matter (a smooth function of l) comes from that, the rest from linear theory
            t = '%s_%s_%d_isw' % (n, k, j)
            B = (P[q] * N[q, None]).sum(0)
            K, I = (s.expect[t + '_unit'][q] * N[q, None, None]).sum(0)
            o = (l >= 8) & (l <= 300)
            b = np.polyval(np.polyfit(l[o] / 100, B[o] / K[o], 3, w=np.sqrt((2 * l[o] + 1) * K[o])), l / 100)
            F = np.where(ok, b * I / N[q].sum() / smooth(s.power, 0.05), 0)
            x = (2 * l + 1) / 4 / np.pi * F * b * I / N[q].sum()
            return F, x.sum() * more(x)
        F = lambda q: np.where(ok, smooth((P[q] * N[q, None]).sum(0) / N[q].sum()) / smooth(s.power, 0.05), 0)
        # the expected value: each simulation read with the filter of the others, so that their noise does not count as a pattern. The maps of our own simulations (leave, mine) show all of the lensing, the real ones a little more or less (shows), and the real ones
        # have lost nothing to a grid (more)
        x = np.array(
            [((2 * l + 1) / 4 / np.pi * F([m for m in q if not same(n, m, i)]) * P[i]).sum() for i in q]
        )
        e = np.average(x, weights=N[q])
        if leave is None and sim(n) in PH:
            s.each[n, k, j] = np.array(
                [
                    (
                        np.average((x / e)[o], weights=N[q][o])
                        if (o := np.array(q) % PH[sim(n)] == p).any()
                        else 1.0
                    )
                    for p in range(PH[sim(n)])
                ]
            )  # by simulation: their scatter is the noise of what we expect
        return F(q), e * (s.shows.get(n, 1.0) if leave is None else 1.0) * more(
            (2 * l + 1) * F(q) * smooth((P[q] * N[q, None]).sum(0) / N[q].sum())
        )

    def at(s, v, n, k, j, alm=None, leave=None, fibres=None):
        """the filtered map at these places, in units of the expected value, and which places can be used"""
        key = (n, k, j, leave, fibres, alm is None)
        F, e = s.shape(n, k, j, leave, fibres)
        if key not in s.maps:
            s.maps[key] = (
                hp.alm2map(hp.almxfl(s.alm if alm is None else alm, F), NS, pol=False).astype('f4') / e
            )
        ok = s.use[hp.vec2pix(512, *v.T)]
        return s.maps[key][hp.vec2pix(NS, *v.T)], ok


def measure(which, i, F, n, folder, kinds=KINDS, **kw):
    """for each kind and class: the mean amplitude, and the number of voids used"""
    J = len(CUTS[F.what]) - 1
    out = np.zeros((len(kinds), J, 2))
    for a, k in enumerate(kinds):
        v, c, w, _ = places(which, i, n, k, folder, F.what)
        for j in range(J):
            q = v[c == j]
            if len(q):
                x, ok = F.at(q, n, k, j, **kw)
                out[a, j] = (x * w[c == j])[ok].sum() / w[c == j][ok].sum() if ok.any() else 0, ok.sum()
    return out


SOME = 401 if growth.RULER == 'r00' and not any(TAG.values()) else 101


def sets(n, small=False):
    return (
        [('cut' if small and sim(n) == 'thin' else 'patchy', range(1, SOME))]
        if n.startswith('BOSS')
        else (
            [('abacus', range(25))]
            if n in ('SDSS', 'BGS20')
            else [('ez', range(1, SOME)), ('abacus', range(25))]
        )
    )


def scattered(job):
    name, n, w, ids, folder = job
    F = Filter(name, folder)
    return np.array([measure(w, i, F, n, folder) for i in ids])


EVERY = [10 * p + v for p in range(10) for v in range(4)]
LEVEL = (
    growth.RULER == 'r00' and os.environ.get('LEVEL') != 'fast'
)  # our own surveys: four observers in ten simulations


def reference(n, some=25):
    """the surveys whose voids tell the level of a real map: the mean at places that have nothing to do with it, which is subtracted. Our own surveys, whose voids spread over the sky like the real ones. Until 28 December 2026 (LEVEL=fast) these
    were the fast mocks. But those have 3% to 7% too many voids in one part of the sky and too few in another, and the CMB varies so much on large scales that this shifted the cooling by 1.6 times what we look for (docs/final-method.md)
    """
    return [('r00', i) for i in EVERY] if LEVEL else [(sets(n)[0][0], i) for i in list(sets(n)[0][1])[:some]]


def scatter(folder, what, some=25):
    """the real maps at the mocks' voids"""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    J = [
        (name, n, w, [i for i in ids if os.path.isdir(lists(w, i, folder))])
        for name in MAPS[what]
        for n in SAMPLES
        for w, ids in sets(n)
        + (sets(n, True) if sim(n) == 'thin' else [])
        + ([('r00', EVERY)] if LEVEL else [])
    ]
    out = {}
    [sky(m, folder) for m in MAPS[what]]
    with ProcessPoolExecutor(24, mp_context=get_context('spawn')) as ex:
        Q = [
            (
                j,
                [
                    ex.submit(scattered, (*j[:3], j[3][a : a + some], folder))
                    for a in range(0, len(j[3]), some)
                ],
            )
            for j in J
        ]
        for (name, n, w, _), q in Q:
            out['%s_%s_%s' % (name, n, w)] = np.concatenate([x.result() for x in q])
    np.savez(named(folder, 'scatter', what), **out)


def level(q, what, n, leave=-1, small=False):
    """the level of each map for each kind and class of voids, in units of the expected value: array (map, kind, class). leave: without this simulation"""
    if not LEVEL:
        return np.array(
            [
                np.concatenate([q['%s_%s_%s' % (m, n, w)] for w, _ in sets(n, small)])[..., 0].mean(0)
                for m in MAPS[what]
            ]
        )
    X = np.array([q['%s_%s_r00' % (m, n)] for m in MAPS[what]])[:, np.array(EVERY) // 10 != leave]
    k = X[..., 1] > 0
    return (X[..., 0] * k).sum(1) / np.maximum(k.sum(1), 1)


def hidden(i, folder, what):
    out = {}
    for name in MAPS[what]:
        F = Filter(name, folder, True)
        for n in SAMPLES:
            a = own(num(n, i), folder, n)[what]
            e = np.array(
                [
                    [
                        F.shape(n, k, j, i)[1] / F.shape(n, k, j, fibres=False)[1] if k != 'vide' else 1.0
                        for j in range(len(CUTS[what]) - 1)
                    ]
                    for k in KINDS
                ]
            )  # in units of what all simulations expect: without one of them, the expected value of a small class can come close to zero
            for tag, alm in (('alone', a), ('noisy', a + F.alm)):
                F.maps = {}
                use, F.use = F.use, np.ones_like(F.use) if tag == 'alone' else F.use
                y = measure(sim(n), num(n, i), F, n, folder, alm=alm, leave=i)
                y[..., 0] *= e
                out['%s_%s_%s' % (name, n, tag)] = y
                F.use = use
        print(name, i, 'done', flush=True)
    return out


def closed(folder, what):
    """the voids of a simulation on its own map, seen through the filter that the nine other simulations have taught: is the amplitude 1? alone: its map without noise. noisy: added to the real map, in which its voids have no part"""
    for name in MAPS[what]:
        sky(name, folder)
    Q = ten(hidden, folder, what)
    out = {k: [q[k] for q in Q] for k in Q[0]}
    np.savez(named(folder, 'closed', what), **{k: np.array(v) for k, v in out.items()})
    q = np.load(named(folder, 'scatter', what))
    for name in MAPS[what]:
        for n in SAMPLES:
            X = np.concatenate([q['%s_%s_%s' % (name, n, w)] for w, _ in sets(n, True)])
            line = []  # the stand-in for BOSS has a smaller sky, so BOSS's mocks must have the same
            for tag in ('alone', 'noisy'):
                Y = out['%s_%s_%s' % (name, n, tag)]
                for a, k in enumerate(KINDS):
                    use = usable(X[:, a])
                    if not use.any():
                        line.append(k + ' too few')
                        continue
                    C = np.atleast_2d(np.cov(X[:, a][:, use, 0].T))
                    A = np.array(
                        [
                            combine(
                                y[a, use, 0],
                                (
                                    level(q, what, n, i % 10, True)[MAPS[what].index(name), a, use]
                                    if tag == 'noisy'
                                    else 0
                                ),
                                C,
                            )[0]
                            for i, y in enumerate(Y)
                        ]
                    )
                    line.append('%s %.2f ± %.2f' % (k, *spread(A)))
            print(
                '%-6s %-8s amplitude, should be 1 | alone: ' % (name, n)
                + ', '.join(line[:3])
                + ' | noisy: '
                + ', '.join(line[3:]),
                flush=True,
            )
    T = {}
    for n in SAMPLES:
        X, use = rows(q, what, n, True)
        w, mean, s = total(X[:, use])
        Y = {
            t: np.concatenate(
                [np.array(out['%s_%s_%s' % (m, n, t)])[:, :2, :, 0] for m in MAPS[what]], 1
            ).reshape(MANY, -1)[:, use]
            for t in ('alone', 'noisy')
        }
        a, b = Y['alone'] @ w, np.array(
            [(y - level(q, what, n, i % 10, True)[:, :2].ravel()[use]) @ w for i, y in enumerate(Y['noisy'])]
        )
        m = s / (len(EVERY) if LEVEL else len(X)) ** 0.5
        print(
            'all maps, large and small, %-8s alone %.2f ± %.2f, noisy %.2f ± %.2f, error of one survey %.2f'
            % (n, *spread(a), spread(b)[0], np.hypot(spread(b)[1], m), s),
            flush=True,
        )
        T[n] = a, b, s**-2, m  # with the noise of the level
    g = sum(x[2] for x in T.values())
    print(
        'all samples together, by the inverse squares of their errors: alone %.3f ± %.3f, noisy %.3f ± %.3f'
        % (
            *spread(sum(x[0] * x[2] for x in T.values()) / g),
            spread(q := sum(x[1] * x[2] for x in T.values()) / g)[0],
            np.hypot(spread(q)[1], sum((x[2] * x[3]) ** 2 for x in T.values()) ** 0.5 / g),
        ),
        flush=True,
    )


GROUPS = {
    'all': SAMPLES,
    'DESI': ('BGS20', 'BGS', 'LRG1', 'LRG2', 'LRG+ELG'),
    'BOSS': ('BOSS1', 'BOSS2'),
    'z < 0.4': ('SDSS', 'BGS20', 'BGS'),
    'z > 0.4': ('BOSS1', 'BOSS2', 'LRG1', 'LRG2', 'LRG+ELG'),
}


def total(X, mix=0.3):
    """how to add up all maps, both of our kinds of voids and all classes of one sample: weights (they add up to 1), mean and error. X: the scatter, one row for each mock. The error is that of mocks which had no say in the weights"""
    from growth import inverse

    def w(x):
        q = inverse(x, mix) @ np.ones(x.shape[1])
        return q / q.sum()

    t = np.arange(len(X)) % 10
    a = np.concatenate([(X[t == k] - X[t != k].mean(0)) @ w(X[t != k]) for k in range(10)])
    return w(X), X.mean(0), a.std(ddof=1) * (1 + 1 / len(X)) ** 0.5


def rows(q, what, n, small=False):
    """from the readings q of all mocks: maps, large and small voids, and classes in one row, and which of them can be used"""
    X = np.concatenate(
        [np.concatenate([q['%s_%s_%s' % (m, n, w)] for w, _ in sets(n, small)])[:, :2] for m in MAPS[what]], 1
    )
    return X[..., 0].reshape(len(X), -1), (X[..., 1].mean(0) > 20).ravel()


def summed(job):
    """the voids of one sample as a map on the sky, each class with its filter and weight, so that this map times the real one is the sample's total amplitude: its transform, for each real map"""
    which, i, n, folder, what, W = job
    out = []
    for b, m in enumerate(MAPS[what]):
        F = Filter(m, folder)
        U = np.zeros(hp.Alm.getsize(LMAX), complex)
        for a, k in enumerate(KINDS[:2]):
            v, c, w, _ = places(which, i, n, k, folder, F.what)
            ok = F.use[hp.vec2pix(512, *v.T)]
            for j in range(len(CUTS[F.what]) - 1):
                o = ok & (c == j)
                u = W.reshape(len(MAPS[what]), 2, -1)[b, a, j]
                if u and o.any():
                    f, e = F.shape(n, k, j)
                    U += (
                        u
                        / e
                        * hp.almxfl(
                            hp.map2alm(
                                np.bincount(hp.vec2pix(NS, *v[o].T), w[o], 12 * NS**2)
                                / hp.nside2pixarea(NS)
                                / w[o].sum(),
                                lmax=LMAX,
                                iter=0,
                            ),
                            f,
                        )
                    )
        out.append(U)
    return out


def shared(folder, what, W, some=25):
    """covariance of the samples' totals: several samples have voids at the same places, in front of the same noise. From the power of the maps, and the places of the real voids, less those of the simulated voids that tell the level,
    which is taken away in the measurement, too"""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    jobs = [('real', 0, n, folder, what, W[n]) for n in SAMPLES] + [
        (w, i, n, folder, what, W[n]) for n in SAMPLES for w, i in reference(n, some)
    ]
    some = len(reference(SAMPLES[0], some))
    with ProcessPoolExecutor(32, mp_context=get_context('spawn')) as ex:
        Q = list(ex.map(summed, jobs))
    U = {n: np.array(Q[a]) - np.mean(Q[len(SAMPLES) + a * some :][:some], 0) for a, n in enumerate(SAMPLES)}
    A = [sky(m, folder)[0] for m in MAPS[what]]
    f = [np.load(folder + '/cross/sky_%s.npz' % m)['sky'] for m in MAPS[what]]
    l = np.arange(LMAX + 1)
    M = range(len(A))
    P = {(a, b): smooth(hp.alm2cl(A[a], A[b]) / (f[a] * f[b]).mean(), 0.05) for a in M for b in M}
    return np.array(
        [
            [
                sum(((2 * l + 1) * P[a, b] * hp.alm2cl(U[n][a], U[o][b])).sum() for a in M for b in M)
                for o in SAMPLES
            ]
            for n in SAMPLES
        ]
    )


def together(a, C, names):
    """one amplitude of several samples: value, error, chi2, weights"""
    i = [SAMPLES.index(n) for n in names]
    W = np.linalg.solve(C[np.ix_(i, i)], np.ones(len(i)))
    m = (W * a[i]).sum() / W.sum()
    d = a[i] - m
    return m, W.sum() ** -0.5, d @ np.linalg.solve(C[np.ix_(i, i)], d), W / W.sum()


def noise(each, W, what):
    """covariance of what we expect of each sample, lost fibres included, from the scatter between the ten simulations"""
    if growth.RULER != 'r00' or not any(each.values()):
        return np.zeros((len(SAMPLES),) * 2)
    Y = np.array(
        [
            sum(
                W[n].reshape(len(MAPS[what]), 2, -1)[b, KINDS.index(k), j] * (x - 1)
                for b, m in enumerate(MAPS[what])
                for (o, k, j), x in each[m].items()
                if o == n and k in KINDS[:2]
            )
            for n in SAMPLES
        ]
    )
    return np.cov(Y) / Y.shape[1]


def theirs(p, folder, what):
    out = {}
    for name in MAPS[what]:
        F = Filter(name, folder)
        F.use = np.ones_like(F.use)
        for n in growth.FIBRES:
            for tag, w in (('with', True), ('without', False)):
                F.maps = {}
                out['%s_%s_%s' % (name, n, tag)] = measure(
                    'abacus',
                    p,
                    F,
                    n,
                    folder,
                    KINDS[:2],
                    alm=own(p, folder, n, which='abacus')[what],
                    leave=p,
                    fibres=w,
                )[..., 0]
    print(name, p, 'done', flush=True)
    return out


def desi(folder, what):
    """a test: the voids of DESI's own mocks on the maps of their own matter, seen through the filters of our surveys in the nine other simulations. 1 if our surveys with the effect of the fibres say what DESI's mocks show. Their galaxies cluster a little less or more than ours"""
    from concurrent.futures import ProcessPoolExecutor

    for m in MAPS[what]:
        sky(m, folder)
    with ProcessPoolExecutor(10) as ex:
        Q = list(ex.map(theirs, range(10), [folder] * 10, [what] * 10))
    q = np.load(named(folder, 'scatter', what))
    np.savez(named(folder, 'desi', what), **{k: np.array([x[k] for x in Q]) for k in Q[0]})
    for n in growth.FIBRES:
        X, use = rows(q, what, n)
        w = total(X[:, use])[0]
        print(
            "the lensing in DESI's own mocks over what we expect, %-8s " % n
            + ', '.join(
                '%s the effect of the fibres %.3f ± %.3f'
                % (
                    t,
                    (
                        y := np.array(
                            [
                                np.concatenate([x['%s_%s_%s' % (m, n, t)] for m in MAPS[what]]).ravel()[use]
                                @ w
                                for x in Q
                            ]
                        )
                    ).mean(),
                    y.std(ddof=1) / len(y) ** 0.5,
                )
                for t in ('with', 'without')
            ),
            flush=True,
        )


def newer(job):
    """the voids of one of our surveys in a simulation that nothing was learned from, on the lensing map of its own matter with the real map added as noise: readings by map, kind and class"""
    i, folder, new, what = job
    out = {}
    for name in MAPS[what]:
        F = Filter(name, folder, True)
        a = own(i, new, 'BGS')[what]
        for n in SAMPLES:
            for tag, alm in (('alone', a), ('noisy', a + F.alm)):
                F.maps = {}
                use, F.use = F.use, np.ones_like(F.use) if tag == 'alone' else F.use
                out['%s_%s_%s' % (name, n, tag)] = measure(
                    'r00', i, F, n, new, KINDS[:2], alm=alm, fibres=False
                )[..., 0]
                F.use = use
    print(i, 'done', flush=True)
    return out, F.each


def fresh(folder, new, what):
    """rule 5 of the test set (docs/test-set.md), once: the lensing around the voids of simulations that nothing was learned from, with the noise of the real maps. Filters, weights and expected values are those of the ten others"""
    from concurrent.futures import ProcessPoolExecutor

    ids = [
        i
        for i in range(100, 250)
        if os.path.exists(new + '/skymaps/c000_%03d.npz' % i) and os.path.isdir(lists('r00', i, new))
    ]
    q = np.load(named(folder, 'scatter', what))
    for m in MAPS[what]:
        sky(m, folder)
    with ProcessPoolExecutor(10) as ex:
        Q = [r[0] for r in ex.map(newer, [(i, folder, new, what) for i in ids])]
    np.savez(
        named(folder, 'fresh', what), ids=np.array(ids), **{k: np.array([x[k] for x in Q]) for k in Q[0]}
    )
    A = {'alone': [], 'noisy': []}
    S, W = [], {}
    for n in SAMPLES:
        X, use = rows(q, what, n)
        w, mean, s = total(X[:, use])
        S.append(s)
        W[n] = np.zeros(len(use))
        W[n][use] = w
        for t in A:
            A[t].append(
                [
                    (
                        np.concatenate([x['%s_%s_%s' % (m, n, t)] for m in MAPS[what]]).ravel()[use]
                        - (level(q, what, n)[:, :2].ravel()[use] if t == 'noisy' else 0)
                    )
                    @ w
                    for x in Q
                ]
            )
        print(
            '%-8s lensing around the voids of the new simulations, without noise %.3f ± %.3f, with the noise of the real maps %.3f ± %.3f'
            % (
                n,
                *(
                    (y := np.array(A[t][-1])).mean() if b == 0 else y.std(ddof=1) / len(y) ** 0.5
                    for t in A
                    for b in (0, 1)
                ),
            ),
            flush=True,
        )
    each = {}
    for m in MAPS[what]:  # the noise of what we expect: from the ten simulations that taught it
        F = Filter(m, folder)
        [
            F.shape(n, k, j, fibres=False)
            for n in SAMPLES
            for k in KINDS[:2]
            for j in range(len(CUTS[what]) - 1)
        ]
        each[m] = F.each
    w = 1 / np.array(S) ** 2
    w /= w.sum()
    N = (w @ noise(each, W, what) @ w) ** 0.5
    for t in A:
        y = w @ np.array(A[t])
        s = (y.var(ddof=1) / len(y) + N**2) ** 0.5
        print(
            '%s, all samples: %.3f ± %.3f (of which what we expect %.3f), %d surveys'
            % (t, y.mean(), s, N, len(y))
            + (
                ''
                if t == 'alone'
                else ' | RULE 5: %+.1f sigma from 1, %s'
                % ((y.mean() - 1) / s, 'passed' if abs(y.mean() - 1) <= 2 * s else 'FAILED')
            ),
            flush=True,
        )


def real(folder, what):
    """the measurement"""
    q = np.load(named(folder, 'scatter', what))
    out = {}
    each = {}
    say = lambda tag, y, X, o, L: print(
        '%-28s A = %.2f ± %.2f' % ((tag,) + (lambda w, m, s: ((y[o] - L[o]) @ w, s))(*total(X[:, o]))),
        flush=True,
    )
    for name in MAPS[what]:
        F = Filter(name, folder)
        for n in SAMPLES:
            F.maps = {}
            out['%s_%s' % (name, n)] = measure('real', 0, F, n, folder)
        each[name] = F.each
    A, S, W = np.zeros(len(SAMPLES)), np.zeros(len(SAMPLES)), {}
    for i, n in enumerate(SAMPLES):
        L = level(q, what, n)
        for b, m in enumerate(MAPS[what]):
            X = np.concatenate([q['%s_%s_%s' % (m, n, w)] for w, _ in sets(n)])
            y = out['%s_%s' % (m, n)]
            use = usable(X)
            for a, k in enumerate(KINDS):
                if use[a].any():
                    o = X[:, a, :, 1].sum(1) > 0
                    say(
                        '%s, %s, %s' % (n, m, k), y[a, :, 0], X[o, a, :, 0], use[a], L[b, a]
                    )  # only 100 of the fast mocks have VIDE's voids
        X, use = rows(q, what, n)
        y = np.concatenate([out['%s_%s' % (m, n)][:2] for m in MAPS[what]])[..., 0].ravel()
        w, _, S[i] = total(X[:, use])
        A[i] = (y[use] - L[:, :2].ravel()[use]) @ w
        W[n] = np.zeros(len(use))
        W[n][use] = w
    P = shared(folder, what, W)
    N = noise(each, W, what)
    C = P + N
    T = named(folder, 'closed', what)
    T = np.load(T) if os.path.exists(T) else None
    f = named(folder, 'halos', what)
    H = halos(np.load(f), W, what) if os.path.exists(f) and growth.RULER == 'r00' else None
    out['chance'] = P
    out['covariance'] = C
    C = C if H is None else C + H.T @ H
    d = np.sqrt(np.diag(C))
    part = lambda M, w=None: np.sqrt(np.diag(M)) if w is None else (w @ M @ w) ** 0.5
    print(
        'large and small voids, all maps. The parts of the error: chance, from the power of the maps at the places of the real voids (in brackets, from the mocks), the noise of what we expect, and the recipes for the galaxies'
    )
    for i, n in enumerate(SAMPLES):
        out[n] = np.array([A[i], d[i], part(P)[i]])
        print(
            '%-28s A = %.2f ± %.2f | %.3f (%.3f), %.3f, %.3f'
            % (n, A[i], d[i], part(P)[i], S[i], part(N)[i], 0 if H is None else part(H.T @ H)[i])
        )
    print('correlations:\n', np.round(C / np.outer(d, d), 2))
    if H is not None:
        out['halos'] = H
        print(
            'what other recipes for the galaxies (r01 to r14, in pairs) do to the amplitudes, half the difference of each pair:'
        )
        [
            print(
                '%-8s ' % n
                + ' '.join('%+.3f' % v for v in H[:, i])
                + ' | together ± %.3f' % (H[:, i] ** 2).sum() ** 0.5
            )
            for i, n in enumerate(SAMPLES)
        ]
    for g, names in GROUPS.items():
        a, s, x, w = together(A, C, names)
        t = (
            None
            if T is None
            else np.array(
                [
                    sum(
                        v
                        * (
                            (
                                np.concatenate([T['%s_%s_alone' % (m, n)][i][:2] for m in MAPS[what]])[
                                    ..., 0
                                ].ravel()
                            )
                            @ W[n]
                        )
                        for v, n in zip(w, names)
                    )
                    for i in range(MANY)
                ]
            )
        )
        u = np.array([w[names.index(n)] if n in names else 0.0 for n in SAMPLES])
        out[g] = np.array([a, s, x])
        out[g + '_weights'] = w
        out[g + '_names'] = np.array(names)
        out[g + '_parts'] = np.array([part(P, u), part(N, u), 0 if H is None else part(H.T @ H, u)])
        print(
            '%-28s A = %.3f ± %.3f (chi2 %.1f for %d)' % (g, a, s, x, len(names) - 1)
            + (
                ''
                if t is None
                else ' | the same with the voids and maps of the simulations: %.3f ± %.3f' % tuple(spread(t))
            )
            + ' | the parts of the error: chance %.3f, the noise of what we expect %.3f, recipes %.3f'
            % tuple(out[g + '_parts']),
            flush=True,
        )
    np.savez(named(folder, 'real', what), **out)


def versions(folder):
    """the checks with other versions of the lensing maps, in units of the lensing that we expect: each should show nothing. After LENS=<version> cross.py mocks kappa and real kappa for each"""
    far = []
    for v, says in VERSIONS.items():
        f = folder + '/cross/real_kappa-%s.npz' % v
        if not os.path.exists(f):
            print('%-20s not measured' % v)
            continue
        q = np.load(f)
        a, s, x = q['all']
        far.append(abs(a / s))
        print(
            '%-20s all %+.3f ± %.3f (%+.1f sigma, chi2 %.1f for 7), DESI %+.3f ± %.3f, BOSS %+.3f ± %.3f | '
            % (v, a, s, a / s, x, *q['DESI'][:2], *q['BOSS'][:2])
            + ' '.join('%s %+.2f ± %.2f' % (n, *q[n][:2]) for n in SAMPLES)
            + ' | '
            + says
        )
    print(
        'RULE: none beyond 3 sigma, and at most one beyond 2: %s'
        % (
            'passed'
            if len(far) == len(VERSIONS) and max(far) <= 3 and sum(x > 2 for x in far) <= 1
            else 'FAILED' if len(far) == len(VERSIONS) else 'incomplete'
        )
    )


def other(job):
    """the voids of one of our surveys with the galaxies of another recipe, on the map of its own matter, seen through the filters that r00 has taught"""
    r, i, folder, what = job
    j = next(j for j in range(MANY) if num('BGS', j) == i)
    out = {}
    for m in MAPS[what]:
        F = Filter(m, folder)
        F.use = np.ones_like(F.use)
        for n in SAMPLES:
            out['%s_%s' % (m, n)] = measure(
                r, i, F, n, folder, KINDS[:2], alm=own(i, folder, n)[what], leave=j
            )[..., 0]
            F.maps = {}
    print(r, i, 'done', flush=True)
    return out


def recipes(folder, what):
    """what if the galaxies sat in their halos in another way? The lensing at the voids of all recipes in the same simulations and for the same observers"""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    for m in MAPS[what]:
        sky(m, folder)
    R = ['r%02d' % r for r in range(15)]
    J = [
        (r, 10 * p + v, folder, what)
        for r in R
        for p in range(6)
        for v in range(2)
        if all(os.path.isdir(lists(q, 10 * p + v, folder)) for q in R)
    ]
    with ProcessPoolExecutor(24, mp_context=get_context('spawn')) as ex:
        Q = list(ex.map(other, J))
    np.savez(
        named(folder, 'halos', what),
        **{'%s_%s' % (r, k): np.array([q[k] for j, q in zip(J, Q) if j[0] == r]) for r in R for k in Q[0]},
    )


def halos(q, W, what):
    """half the difference that each pair of recipes makes to the amplitude of each sample: array (pair, sample)"""
    A = {
        r: np.array(
            [
                np.concatenate([q['%s_%s_%s' % (r, m, n)] for m in MAPS[what]], 1)
                .reshape(-1, len(W[n]))
                .mean(0)
                @ W[n]
                for n in SAMPLES
            ]
        )
        for p in growth.PAIRS
        for r in p
    }
    return np.array([(A[b] - A[a]) / 2 for a, b in growth.PAIRS])


def usable(X):
    return (X[..., 1].mean(0) > 20) & (X[..., 0].std(0) > 0)  # enough voids, and something to expect of them


def combine(A, mean, C):
    """one amplitude from several, weighted with their covariance"""
    W = np.linalg.solve(C, np.ones(len(A)))
    return (W * (A - mean)).sum() / W.sum(), 1 / np.sqrt(W.sum()), W / W.sum()


def forecast(folder, what):
    q = np.load(named(folder, 'scatter', what))
    for name in MAPS[what]:
        for n in SAMPLES:
            X = np.concatenate([q['%s_%s_%s' % (name, n, w)] for w, _ in sets(n)])
            line = []
            for a, k in enumerate(KINDS):
                x = X[:, a, :, 0]
                use = usable(X[:, a])
                if not use.any():
                    line.append(k + ': too few')
                    continue
                C = np.atleast_2d(np.cov(x[:, use].T))
                s = combine(x[0, use], 0, C)
                line.append(
                    '%s: %5.0f voids, by chance classes ' % (k, X[:, a, :, 1].mean(0).sum())
                    + ' '.join('%.2f' % v for v in np.sqrt(np.diag(C)))
                    + ', all %.3f' % s[1]
                )
            use = X[:, :2, :, 1].mean(0).ravel() > 20
            x = X[:, :2, :, 0].reshape(len(X), -1)[:, use]
            print(
                '%-6s %-8s error of A | ' % (name, n)
                + ' | '.join(line)
                + ' | large and small together %.3f' % combine(x[0], 0, np.cov(x.T))[1],
                flush=True,
            )


def crowd(p, use):
    """the galaxies of one cap on the sky, less those expected, how many they are, and on how much of the sky (steradian)"""
    r = np.sqrt((p.g**2).sum(1))
    g = (r >= p.d0) & (r < p.d1)
    s = np.sqrt((p.r**2).sum(1))
    e = (s >= p.d0) & (s < p.d1)
    a, b = (hp.vec2pix(NS, *x.T.astype('f8')) for x in (p.g[g], p.r[e]))
    u = hp.ud_grade(use.astype('f4'), NS) > 0.5
    a, wa = a[u[a]], p.wg[g][u[a]]
    b, wb = b[u[b]], p.wr[e][u[b]]
    return (
        (np.bincount(a, wa, 12 * NS**2) - np.bincount(b, wb, 12 * NS**2) * wa.sum() / wb.sum())
        / hp.nside2pixarea(NS),
        wa.sum(),
        (hp.ud_grade(p.outline.sky.astype('f4'), 512) * use).sum() * hp.nside2pixarea(512),
    )


def crowds(job):
    """for one sample of the real surveys (i < 0) or of simulation i: the transforms of its galaxies on the sky and of the lensing at them, for each real map"""
    import mocks
    import shutil

    i, n, folder, work, which = job
    src = folder
    out = []
    j = i if which else num(n, i)
    if i >= 0:
        src = work + '/gal%s%03d_%s' % (which, i, n)
        shutil.rmtree(src, ignore_errors=True)
        mocks.small(which or sim(n), j, src, folder, set(surveys.SLICES[n][0]))
    P = [surveys.load(n, c, src) for c in surveys.CAPS]
    for m in MAPS['kappa']:
        a, use, _ = sky(m, folder)
        M = [crowd(p, use) for p in P]
        g = hp.map2alm(sum(x[0] for x in M) / sum(x[1] for x in M), lmax=LMAX, iter=0)
        out.append(
            (
                4 * np.pi * hp.alm2cl(own(j, folder, n, which=which)['kappa'] if i >= 0 else a, g),
                hp.alm2cl(g) * (4 * np.pi) ** 2,
            )
        )
    if i >= 0:
        shutil.rmtree(src, ignore_errors=True)
    return np.array(out)


def galaxies(folder, work, a=40, b=400):
    """the same measurement with the galaxies themselves instead of the voids: the lensing at the galaxies of each sample, over that in the simulations"""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    J = [(i, n, folder, work, '') for i in range(-1, 10) for n in SAMPLES] + [
        (p + 100 * d, n, folder, work, w)
        for w, D in (('abacus', 1), ('whole', 2))
        for d in range(D)
        for p in range(10)
        for n in growth.FIBRES
        if growth.RULER == 'r00'
    ]
    l = np.arange(LMAX + 1)
    o = (l >= a) & (l <= b)
    out = {}
    with ProcessPoolExecutor(12, mp_context=get_context('spawn')) as ex:
        V = {(j[4], *j[:2]): q for j, q in zip(J, ex.map(crowds, J))}
    Q = {
        k[1:]: q
        + (
            V['abacus', k[1], k[2]] - (V['whole', k[1], k[2]] + V['whole', k[1] + 100, k[2]]) / 2
            if ('abacus', k[1], k[2]) in V
            else 0
        )
        for k, q in V.items()
        if not k[0]
    }  # with what lost fibres do, from DESI's own mocks
    K = [sky(m, folder)[2] for m in MAPS['kappa']]
    shows = [Filter(m, folder).shows for m in MAPS['kappa']]
    for n in SAMPLES:
        x, S = Q[-1, n], np.array([Q[i, n] for i in range(10)])
        num = den = var = 0
        line = []
        T = [0, 0]
        for m, name in enumerate(MAPS['kappa']):
            P = smooth(S[:, m, 0].mean(0))
            c = smooth(K[m], 0.05)
            g = smooth(x[m, 1], 0.05)
            F = np.where(o, P / c / g, 0)
            D = ((2 * l + 1) * F * P).sum()
            q = shows[m].get(n, 1.0) * ((2 * l + 1) * F * P * grid(n)).sum() / D
            A = ((2 * l + 1) * F * x[m, 0]).sum() / D / q
            s = np.sqrt(((2 * l + 1) * c * x[m, 1] * F**2).sum()) / D / q
            t = ((2 * l + 1) * F * S[:, m, 0]).sum(1) / D
            line.append('%s %.3f ± %.3f' % (name, A, s))
            T[m] = (A, s, t.std(ddof=1) / 10**0.5)
            for u, v in ((40, 100), (100, 200), (200, 400)):
                k = (l >= u) & (l < v)
                line.append(
                    'l %d-%d %.2f'
                    % (u, v, ((2 * l + 1) * F * x[m, 0])[k].sum() / ((2 * l + 1) * F * P)[k].sum())
                )
        w = np.array([1 / q[1] ** 2 for q in T])
        out[n] = np.array([sum(q[0] * v for q, v in zip(T, w)) / w.sum(), w.sum() ** -0.5, T[0][2]])
        print(
            '%-8s lensing at the galaxies over the simulations: %s | both, as if independent, %.3f ± %.3f; noise of the simulations %.3f'
            % (n, ', '.join(line), *out[n]),
            flush=True,
        )
        out[n + '_real'], out[n + '_sims'] = x.astype('f4'), S.astype('f4')
    np.savez(folder + '/cross/galaxies.npz', power=np.array(K), **out)


def rings(v, z, w, alm, W, R):
    """the mean map at these comoving distances from the voids, each void weighted with w. In steps of 0.05 in redshift, so that an angle is a distance"""
    from scipy.special import eval_legendre

    out = np.zeros(len(R))
    n = 0
    l = np.arange(LMAX + 1)
    for a in np.arange(0, 1.15, 0.05):
        k = (z >= a) & (z < a + 0.05)
        if k.sum() < 5:
            continue
        m = np.bincount(hp.vec2pix(NS, *v[k].T), w[k], 12 * NS**2) / hp.nside2pixarea(NS)
        P = 4 * np.pi * hp.alm2cl(alm, hp.map2alm(m, lmax=LMAX, iter=0)) * W
        x = np.cos(R / np.average(surveys.dist(z[k]), weights=w[k]))
        out += (((2 * l + 1) / 4 / np.pi * P)[:, None] * eval_legendre(l[:, None], x[None])).sum(0)
        n += w[k].sum()
    return out / n


SETS = {'DESI': ('BGS', 'LRG1', 'LRG2', 'LRG+ELG'), 'BOSS': ('BOSS1', 'BOSS2')}
RINGS = np.arange(0, 181, 6.0) + 1e-3


def around(job):
    """the mean map around the voids of one list, weighted with the chance of being truly empty. own: on the map of its own simulation, from the matter near each sample"""
    which, i, group, k, name, folder, mine = job
    what = 'isw' if name in ('isw', 'smica') else 'kappa'
    a, b = RANGE[root(name)]
    l = np.arange(LMAX + 1)
    W = np.where((l >= a) & (l <= b), np.exp(-0.5 * (l * np.radians(0.5) / 2.355) ** 2), 0)
    out = n = 0  # both maps smoothed to half a degree
    if not mine:
        alm, use, _ = sky(name, folder)
    for s in SETS[group]:
        v, _, p, z = places(which, i, s, k, folder, 'isw')
        if mine:
            alm = own(i, folder, s, which=which)[what]
        else:
            ok = use[hp.vec2pix(512, *v.T)]
            v, p, z = v[ok], p[ok], z[ok]
        if len(z):
            out = out + p.sum() * rings(v, z, p, alm, W * (grid(s) if mine else 1), RINGS)
            n += p.sum()
    return out / n


def profile(folder, what, some=40):
    """for the figure: the mean map around all large and all small voids of DESI and of BOSS. Real map, real map at the voids of the mocks, and the simulations"""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    J = {}
    for name in MAPS[what]:
        for g in SETS:
            for k in KINDS[:2]:
                key = '%s_%s_%s_' % (name, g, k)
                J[key + 'real'] = [('real', 0, g, k, name, folder, False)]
                J[key + 'mocks'] = [
                    (w, i, g, k, name, folder, False)
                    for w, i in (
                        reference(SETS[g][0])
                        if LEVEL
                        else [('patchy' if g == 'BOSS' else 'ez', i) for i in range(1, some + 1)]
                    )
                ]
                J[key + 'simulated'] = [
                    (sim(SETS[g][0]), num(SETS[g][0], i), g, k, name, folder, True) for i in range(10)
                ]
                J |= {
                    key + w: [(w, p + 100 * d, g, k, name, folder, True) for p in range(10) for d in range(D)]
                    for w, D in (('abacus', 1), ('whole', 4))
                    if g == 'DESI' and growth.RULER == 'r00'
                }
    with ProcessPoolExecutor(24, mp_context=get_context('spawn')) as ex:
        Q = iter(list(ex.map(around, [j for v in J.values() for j in v])))
        out = {k: np.array([next(Q) for _ in v]) for k, v in J.items()}
    for k in [k[:-6] for k in out if k.endswith('_abacus')]:
        out[k + 'simulated'] += out[k + 'abacus'] - out[k + 'whole'].reshape(10, 4, -1).mean(
            1
        )  # with what lost fibres do
    np.savez(folder + '/cross/profile_%s.npz' % what, R=RINGS, **out)


if __name__ == '__main__':
    job, folder = sys.argv[1], sys.argv[-1]
    os.makedirs(folder + '/cross', exist_ok=True)
    if job == 'prepare':
        prepare(folder)
    if job == 'mocks':
        scatter(folder, sys.argv[2])
        forecast(folder, sys.argv[2])
    if job == 'forecast':
        forecast(folder, sys.argv[2])
    if job == 'closed':
        closed(folder, sys.argv[2])
    if job == 'recipes':
        recipes(folder, sys.argv[2])
    if job == 'desi':
        desi(folder, sys.argv[2])
    if job == 'fresh':
        fresh(sys.argv[3], folder, sys.argv[2])
    if job == 'real':
        real(folder, sys.argv[2])
    if job == 'versions':
        versions(folder)
    if job == 'profile':
        profile(folder, sys.argv[2])
    if job == 'galaxies':
        galaxies(folder, sys.argv[2])
    if job == 'normal':
        normal(folder, sys.argv[2], int(sys.argv[3]), sys.argv[4])
