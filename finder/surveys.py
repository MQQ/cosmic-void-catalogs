"""The galaxy surveys as the finder needs them.

    python surveys.py reduce /data            once: reads /data/raw, writes galaxies and expected density to /data/small
    p = surveys.load('LRG1', 'NGC', '/data')  one slice of redshift in one cap: p.g, p.wg galaxies, p.r, p.wr expected density, p.outline, p.spacing, p.d0, p.d1

The expected density of galaxies is smooth: what each place on the sky weighs, from the survey's random points, times a density that changes slowly with distance. The finder gets it as the points
of a cubic lattice with weights. Random points would do the same with noise: with two draws of 25 per galaxy only 79% of the voids are the same (test_mocks.py).

A slice is loaded with 80 Mpc/h more on both sides, where the survey has it, so that a void at the border between two slices is whole. It belongs to the slice of its centre.
"""

import os
import sys
import numpy as np
import healpy as hp
import numba as nb
from types import SimpleNamespace
from scipy.integrate import cumulative_trapezoid
from outline import Outline

OM = float(
    os.environ.get('OM', 0.3152)
)  # flat, as in DESI's own files. Another value in the environment: the same surveys in another map (ap_checks.py)
FLAT = int(
    os.environ.get('FLAT', 0)
)  # 64: no map has any pattern on the sky, neither a false one nor a real one (flatten, in patches of 0.9 degrees). For patterns.py


def source(folder):
    return (
        folder if OM == 0.3152 else folder + '/om%.2f' % OM
    )  # where the small files of the real surveys in this map are


def home(folder):
    return (
        folder + ('/flat%d' % FLAT if FLAT else '') + ('' if OM == 0.3152 else '/om%.2f' % OM)
    )  # where what is made in this map belongs


def usual(folder):
    return folder.removesuffix(
        '/flat64'
    )  # the same in the maps as the surveys give them. The lensing and the cooling are read there (cross.py)


_z = np.linspace(0, 3, 30001)
_d = np.r_[0, cumulative_trapezoid(2997.92458 / np.sqrt(OM * (1 + _z) ** 3 + 1 - OM), _z)]


def dist(z):
    return np.interp(z, _z, _d)


def redshift(d):
    return np.interp(d, _d, _z)


def xyz(ra, dec, d):
    a, b = np.radians(np.asarray(ra, 'f8')), np.radians(np.asarray(dec, 'f8'))
    return (
        np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], 1) * np.asarray(d, 'f8')[:, None]
    )


def sky(x):
    d = np.sqrt((x**2).sum(1))
    return np.degrees(np.arctan2(x[:, 1], x[:, 0])) % 360, np.degrees(np.arcsin(x[:, 2] / d)), redshift(d)


# slice: the galaxies in it, and its redshifts
SLICES = {
    'SDSS': (['SDSS'], 0.02, 0.106),
    'BGS20': (['BGS20'], 0.02, 0.24),
    'BGS': (['BGS'], 0.1, 0.4),
    'BOSS1': (['BOSS'], 0.2, 0.5),
    'BOSS2': (['BOSS'], 0.5, 0.75),
    'LRG1': (['LRG'], 0.4, 0.6),
    'LRG2': (['LRG'], 0.6, 0.8),
    'LRG+ELG': (['LRG', 'ELG'], 0.8, 1.1),
}
REACH = {
    'SDSS': (0.02, 0.106),
    'FAINT': (0.02, 0.106),
    'BGS20': (0.02, 0.24),
    'BGS': (0.1, 0.4),
    'BOSS': (0.2, 0.75),
    'LRG': (0.4, 1.1),
    'ELG': (0.8, 1.2),
}  # where each kind of galaxy is complete enough to use
FILES = {
    'LRG': ('LRG', 18),
    'ELG': ('ELG_LOPnotqso', 18),
    'BGS': ('BGS_BRIGHT-21.5', 18),
    'BGS20': ('BGS_BRIGHT', 18),
}  # DESI: file name, and how many of the random files
MAG = -20.0  # BGS20 and SDSS: the galaxies brighter than this, in the r band at z = 0.1, for h = 1
DESI = 'https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/%s_%s_%d_clustering.ran.fits'
CAPS = ('NGC', 'SGC')

# ---------------------------------------------------------------- the expected density

NS, BIN = 512, 5.0
NPIX = 12 * NS**2
MID = np.arange(BIN / 2, 3600, BIN)
EDGES = np.r_[MID - BIN / 2, MID[-1] + BIN / 2]


def pixel(ra, dec):
    return hp.ang2pix(NS, ra, dec, lonlat=True)


def north(ra, dec):
    return (
        (dec > 32.375) & (ra > 80) & (ra < 300)
    )  # DESI's northern imaging, where galaxies were chosen a little differently


def halves():
    return north(*hp.pix2ang(NS, np.arange(NPIX), lonlat=True)).astype('u1')


def weigh(ra, dec, w=None):
    return np.bincount(pixel(ra, dec), w, NPIX)  # the random points as a map of the sky


def count(z, w):
    return np.histogram(dist(z), EDGES, weights=w)[0]


def shells(reach):
    e = np.clip(EDGES, *dist(np.array(reach)))
    return (e[1:] ** 3 - e[:-1] ** 3) / 3


def smooth(n, s=20.0):
    k = np.exp(-0.5 * (np.arange(-20, 21) * BIN / s) ** 2)
    return np.apply_along_axis(np.convolve, -1, n, k / k.sum(), 'same')


def save(folder, kind, gals, place, region, drawn=None, reach=None):
    """gals: ra, dec, z, weight for each cap. place: what each pixel of the sky weighs, for each cap. region: a number for each pixel. The galaxies of a region give its density at each distance, both
    caps together. drawn: random points by region and distance for each cap, if the survey's own are better: in BOSS the small regions took their redshifts from a larger sample. reach: the redshifts between which the
    galaxies fill the map, if not REACH"""
    os.makedirs(folder + '/small', exist_ok=True)
    reach = reach or REACH[kind]
    gals = [[y[(x[2] > reach[0]) & (x[2] < reach[1])] for y in x] for x in gals]
    v = shells(reach)
    f = np.median(np.concatenate([m[m > 0] for m in place]))
    place = [m / f for m in place]
    R = int(region.max()) + 1
    area = np.array([np.bincount(region, m, R) for m in place]) * 4 * np.pi / NPIX
    at = [region[pixel(g[0], g[1])] for g in gals]
    n = np.array([[count(g[2][a == r], g[3][a == r]) for r in range(R)] for g, a in zip(gals, at)])
    ratio = lambda a, b: np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > 1e-9 * b.max())
    for c, cap in enumerate(CAPS):
        if kind == 'SDSS':
            d = np.full(
                (R, len(MID)), n[c].sum() / (v.sum() * area[c].sum())
            )  # one density, because the sample is complete
        elif drawn is None:
            d = ratio(smooth(n.sum(0)), smooth(v) * area.sum(0)[:, None])
        else:
            d = ratio(smooth(drawn[c]), smooth(v) * area[c][:, None])
            d = d * ratio(smooth(n[c].sum(0)), smooth((d * area[c][:, None] * v).sum(0)))
        g = np.stack(gals[c]).astype('f4')
        np.savez(
            folder + '/small/%s_%s.npz' % (kind, cap),
            g=g,
            place=place[c].astype('f4'),
            region=region,
            dens=d,
            reach=np.array(reach),
        )
        print(
            '%s %s: %d galaxies, weights add up to %.0f, expected %.0f'
            % (kind, cap, g.shape[1], g[3].sum(dtype='f8'), (d * area[c][:, None] * v).sum()),
            flush=True,
        )


@nb.njit(cache=True, nogil=True)
def _ring(ns, c, t):
    """HEALPix pixel in ring order. c: cosine of the angle from the pole, t: longitude in quarter turns (0 to 4)"""
    a = abs(c)
    if a <= 2 / 3:
        u = ns * (0.5 + t)
        v = ns * c * 0.75
        jp = int(np.floor(u - v))
        jm = int(np.floor(u + v))
        ir = ns + 1 + jp - jm
        ip = ((jp + jm - ns + 1 + (1 - (ir & 1))) // 2) % (4 * ns)
        return 2 * ns * (ns - 1) + (ir - 1) * 4 * ns + ip
    tp = t - int(t)
    m = ns * np.sqrt(3 * (1 - a))
    jp = int(tp * m)
    jm = int((1 - tp) * m)
    ir = jp + jm + 1
    ip = int(t * ir) % (4 * ir)
    return 2 * ir * (ir - 1) + ip if c > 0 else 12 * ns * ns - 2 * ir * (ir + 1) + ip


@nb.njit(cache=True, nogil=True)
def _sheet(i, a, lo, n1, n2, W, Q, N, r0, r1, f, x, w, q, t):
    """one sheet of the lattice: counts its points that weigh something (x empty), or writes them from place q on. t: what each kind weighs in all"""
    ns = int(round(np.sqrt(W.shape[1] / 12)))
    X = lo[0] + a * i
    n = 0
    low = r0.min() ** 2
    high = r1.max() ** 2
    for j in range(n1):
        Y = lo[1] + a * j
        s = X * X + Y * Y
        ph = (np.arctan2(Y, X) / (0.5 * np.pi)) % 4.0
        if s >= high:
            continue
        for k in range(n2):
            Z = lo[2] + a * k
            d = s + Z * Z
            if d <= low or d >= high:
                continue
            d = np.sqrt(d)
            p = _ring(ns, Z / d, ph)
            u = d / BIN - 0.5
            b = int(u)
            u -= b
            e = 0.0
            for m in range(len(W)):
                if W[m, p] > 0 and d > r0[m] and d < r1[m]:
                    y = W[m, p] * ((1 - u) * N[m, Q[m, p], b] + u * N[m, Q[m, p], b + 1])
                    t[m] += y
                    e += y * f[m]
            if e > 0:
                if len(x):
                    x[q + n, 0] = X
                    x[q + n, 1] = Y
                    x[q + n, 2] = Z
                    w[q + n] = e
                n += 1
    return n


@nb.njit(cache=True, parallel=True)
def _lattice(a, lo, n0, n1, n2, W, Q, N, r0, r1, total):
    c = np.zeros(n0, np.int64)
    t = np.zeros((n0, len(W)))
    no = np.empty((0, 3))
    f = np.ones(len(W))
    for i in nb.prange(n0):
        c[i] = _sheet(i, a, lo, n1, n2, W, Q, N, r0, r1, f, no, f, 0, t[i])
    for m in range(len(W)):
        f[m] = total[m] / t[:, m].sum()
    q = np.cumsum(c) - c
    x = np.empty((c.sum(), 3))
    w = np.empty(c.sum())
    for i in nb.prange(n0):
        _sheet(i, a, lo, n1, n2, W, Q, N, r0, r1, f, x, w, q[i], t[i])
    return x, w


# ---------------------------------------------------------------- from the official files to small ones


def places(r, d, name=''):
    """r: DESI's random points, d: the galaxies of both caps. A random point has the weight of the galaxy that it is drawn from times a weight that belongs to the place. Returns the map of the latter"""
    o = np.argsort(d['TARGETID'])
    ids = d['TARGETID'][o].astype('i8')
    w = d['WEIGHT'][o]
    t = r['TARGETID_DATA'].astype('i8')
    j = np.clip(np.searchsorted(ids, t), 0, len(ids) - 1)
    ok = ids[j] == t
    if ok.mean() < 0.999:
        print('  %s: only %.4f of the random points name a known galaxy' % (name, ok.mean()), flush=True)
    return weigh(r['RA'], r['DEC'], np.where(ok, r['WEIGHT'] / np.maximum(w[j], 1e-9), 0.0))


def inreach(d, kind):
    k = (d['Z'] > REACH[kind][0]) & (d['Z'] < REACH[kind][1])
    return [d[c][k].astype('f8') for c in ('RA', 'DEC', 'Z', 'WEIGHT')]


def desi(folder, kind, first=0, last=None, keep=None):
    """random files first to last - 1. Those that are not on the disk are fetched and thrown away again"""
    import fitsio
    import mocks

    f, n = FILES[kind]
    raw = folder + '/raw/desi/%s_%s'
    dat = [
        fitsio.read(raw % (f, c) + '.fits', columns=['TARGETID', 'RA', 'DEC', 'Z', 'WEIGHT']) for c in CAPS
    ]
    d = np.concatenate(dat)
    col = ['RA', 'DEC', 'WEIGHT', 'TARGETID_DATA']
    m = [0, 0]
    for i in range(first, last or n):
        for j, c in enumerate(CAPS):
            q = raw % (f, c) + '_ran%d.fits' % i
            m[j] = m[j] + places(
                (
                    fitsio.read(q, columns=col)
                    if os.path.exists(q)
                    else mocks.read(DESI % (f, c, i), '/dev/shm/ran', col)
                ),
                d,
                kind,
            )
    return [inreach(q if keep is None else q[np.isin(q['TARGETID'], keep)], kind) for q in dat], m, halves()


def magnitudes(folder):
    """once: the absolute magnitudes of DESI's bright galaxies, out of the FastSpecFit catalog (26 GB), with DESI's correction for the change of galaxies with time (arXiv:2411.12020). DESI's own sample
    above -21.5, made with an older version of that catalog, has 98% of the same galaxies"""
    import fitsio
    import mocks

    f = mocks.fetch(
        'https://data.desi.lbl.gov/public/dr1/vac/dr1/fastspecfit/iron/v2.1/catalogs/fastspec-iron-main-bright.fits',
        '/dev/shm/fastspec',
    )
    h = fitsio.FITS(f)
    print([(e.get_extname(), e.get_nrows() if e.has_data() and hasattr(e, 'get_nrows') else 0) for e in h])
    get = lambda c: next(e[c][:] for e in h if hasattr(e, 'get_colnames') and c in e.get_colnames())
    t, m, z = get('TARGETID'), get('ABSMAG01_SDSS_R'), get('Z')
    os.remove(f)
    o = np.argsort(t)
    np.savez(
        folder + '/raw/desi/magnitudes.npz',
        id=t[o],
        mag=(m + 0.97 * z - 0.095)[o].astype('f4'),
        z=z[o].astype('f4'),
    )
    print(len(t), 'magnitudes')


def luminous(folder):
    m = np.load(folder + '/raw/desi/magnitudes.npz')
    return m['id'][m['mag'] < MAG]  # DESI's galaxies brighter than MAG


def faint(folder):
    """DESI's galaxies up to a magnitude fainter than SDSS's sample, as near as SDSS: two surveys of the same voids without a common galaxy (pairs.py)"""
    import fitsio

    m = np.load(folder + '/raw/desi/magnitudes.npz')
    keep = m['id'][(m['mag'] >= MAG) & (m['mag'] < MAG + 1)]
    dat = [
        fitsio.read(
            folder + '/raw/desi/BGS_BRIGHT_%s.fits' % c, columns=['TARGETID', 'RA', 'DEC', 'Z', 'WEIGHT']
        )
        for c in CAPS
    ]
    return (
        [inreach(q[np.isin(q['TARGETID'], keep)], 'FAINT') for q in dat],
        [np.load(folder + '/small/BGS20_%s.npz' % c)['place'].astype('f8') for c in CAPS],
        halves(),
    )


def boss(folder):
    """chunks 2 to 6 of the north, 800 deg2, were observed first and have fewer galaxies below z = 0.43"""
    import astropy.io.fits as pf

    a, b = REACH['BOSS']
    gals, m, drawn = [], [], []
    region = np.zeros(NPIX, 'u1')
    for cap in CAPS:
        with pf.open(
            folder + '/raw/boss/%s.fits.gz' % ('North' if cap == 'NGC' else 'South'), memmap=False
        ) as h:
            d = h[1].data
            k = (d['Z'] > a) & (d['Z'] < b)
            gals.append(
                [np.asarray(d[c][k], 'f8') for c in ('RA', 'DEC', 'Z')]
                + [np.asarray(d['WEIGHT_SYSTOT'][k] * (d['WEIGHT_CP'][k] + d['WEIGHT_NOZ'][k] - 1), 'f8')]
            )
            chunk, sector = np.asarray(d['ICHUNK'], int), np.asarray(d['ISECT'], int)
        with pf.open(
            folder + '/raw/boss/%s_ran0.fits.gz' % ('North' if cap == 'NGC' else 'South'), memmap=False
        ) as h:
            d = h[1].data
            k = (d['Z'] > a) & (d['Z'] < b)
            r = [np.asarray(d[c][k], 'f8') for c in ('RA', 'DEC', 'Z')]
            rs = np.asarray(d['ISECT'][k], int)
        kind = (
            np.where(chunk == 2, 1, np.where((chunk > 2) & (chunk < 7), 2, 0)) if cap == 'NGC' else 0 * chunk
        )
        vote = np.zeros((max(sector.max(), rs.max()) + 1, 3))
        np.add.at(vote, (sector, kind), 1)
        rk = vote.argmax(1)[rs]
        px = pixel(r[0], r[1])
        v = np.stack([np.bincount(px[rk == j], minlength=NPIX) for j in range(3)])
        region = np.where(v.sum(0) > 0, v.argmax(0), region).astype('u1')
        m.append(v.sum(0).astype('f8'))
        drawn.append(np.array([count(r[2][region[px] == j], None) for j in range(3)]))
    return gals, m, region, drawn


def sdss(folder):
    """the main galaxies brighter than M_r = -20, complete to z = 0.106. Galaxies that got no fiber are in the catalog, too, with the redshift of their neighbor. So the share of the galaxies that we have in a sector is that of the good spectra (FGOTMAIN)
    times all galaxies over those with a spectrum of their own. Until version 1.1 of the catalogs our weight was one over FGOTMAIN alone, which made up for the lost fibers a second time
    """
    import fitsio

    a, b = REACH['SDSS']
    s = fitsio.read(folder + '/raw/sdss/lss_geometry.fits', columns=['FGOTMAIN', 'SECTOR'])
    done = s['FGOTMAIN']
    d = fitsio.read(
        folder + '/raw/sdss/bright0.fits', columns=['RA', 'DEC', 'Z', 'ILSS', 'ABSM', 'LETTER_MASK']
    )
    up = lambda q: (q['RA'] > 100) & (q['RA'] < 280)
    at = s['SECTOR'][d['ILSS']]
    lent = (d['LETTER_MASK'] & 32) > 0
    own, more = (np.bincount(at[q], minlength=s['SECTOR'].max() + 1) for q in (~lent, lent))
    have = np.minimum(
        done * (1 + more / np.maximum(own, 1))[s['SECTOR']], 1.0
    )  # lent: the catalog's own mark, LETTER_FIXED
    d = d[(d['Z'] > a) & (d['Z'] < b) & (d['ABSM'][:, 2] < -20) & (done[d['ILSS']] > 0.5)]
    r = np.concatenate(
        [fitsio.read(folder + '/raw/sdss/ran%d.fits' % i, columns=['RA', 'DEC', 'ILSS']) for i in range(10)]
    )
    r = r[done[r['ILSS']] > 0.5]
    return (
        [
            [d['RA'][k], d['DEC'][k], d['Z'][k].astype('f8'), 1.0 / have[d['ILSS'][k]]]
            for k in (up(d), ~up(d))
        ],
        [weigh(r['RA'][k], r['DEC'][k]).astype('f8') for k in (up(r), ~up(r))],
        np.zeros(NPIX, 'u1'),
    )


# ---------------------------------------------------------------- one slice


def flatten(g, place, z0, z1, ns=32):
    """weights that give every patch of the sky (1.8 degrees for ns = 32) the number of galaxies it should have between z0 and z1, so that no pattern on the sky is left, neither a flaw nor a real one. place: the number expected in each pixel, on any scale.
    Until version 1.1 of the catalogs it was the weight of the pixel alone. That is wrong where a part of the sky has its own density with distance, as a tenth of BOSS's north does (early.py)
    """
    f = hp.nest2ring(ns, hp.ring2nest(NS, np.arange(NPIX)) // (NS // ns) ** 2)
    half = halves()
    px = hp.ang2pix(ns, g[0], g[1], lonlat=True)
    at = half[pixel(g[0], g[1])]
    k = (g[2] > z0) & (g[2] < z1)
    g = g.copy()
    for r in (0, 1):
        q = at == r
        E = np.bincount(f, place * (half == r), 12 * ns**2)
        D = np.bincount(px[q & k], g[3][q & k], 12 * ns**2)
        if D.sum() > 0:
            g[3][q] *= np.clip(E * D.sum() / E.sum() / np.maximum(D, 1e-9), 0.2, 5.0)[px[q]]
    return g


def load(name, cap, folder, margin=80.0, step=0.3):
    """step: of the lattice, in galaxy spacings. 0: no lattice"""
    kinds, z0, z1 = SLICES[name]
    d0, d1 = dist(z0), dist(z1)
    S = [{k: s[k] for k in s.files} for s in (np.load(folder + '/small/%s_%s.npz' % (k, cap)) for k in kinds)]
    near, far = np.array(
        [dist(s['reach'] if 'reach' in s else np.array(REACH[k])) for k, s in zip(kinds, S)]
    ).T
    r0, r1 = np.maximum(near, d0 - margin), np.minimum(far, d1 + margin)
    d0, d1 = max(d0, r0.max()), min(d1, r1.min())
    G, W, n, m = [], [], 0, 0
    if FLAT:
        S = [
            dict(
                s,
                g=flatten(
                    s['g'].astype('f8'),
                    s['place'].astype('f8') * (s['dens'] * shells((z0, z1))).sum(1)[s['region']],
                    z0,
                    z1,
                    FLAT,
                ),
            )
            for s in S
        ]
    for s, a, b in zip(S, r0, r1):
        g = s['g']
        d = dist(g[2])
        k = (d > a) & (d < b)
        n += ((d > d0) & (d < d1)).sum()
        G.append(xyz(g[0][k], g[1][k], d[k]))
        W.append(g[3][k].astype('f8'))
        m = m + hp.ud_grade(s['place'].astype('f8'), 256) / np.median(s['place'][s['place'] > 0])
    O = Outline(m / len(kinds) > 0.3, r0.min(), r1.max())
    area = O.sky.mean() * 4 * np.pi
    s = (area * (d1**3 - d0**3) / 3 / n) ** (1 / 3)
    x = w = None
    if step:
        P = np.stack([q['place'] for q in S]).astype('f8')
        v = np.array(hp.pix2vec(NS, np.flatnonzero(P.sum(0) > 0)))
        a = step * s
        lo = np.minimum((v * r0.min()).min(1), (v * r1.max()).min(1)) - 10
        hi = np.maximum((v * r0.min()).max(1), (v * r1.max()).max(1)) + 10
        num = np.ceil((hi - lo) / a).astype(int)
        x, w = _lattice(
            a,
            lo,
            *num,
            P,
            np.stack([q['region'] for q in S]).astype('i8'),
            np.stack([q['dens'] for q in S]),
            r0,
            r1,
            np.array([q.sum() for q in W]),
        )
    return SimpleNamespace(
        name=name,
        cap=cap,
        g=np.concatenate(G),
        r=x,
        wg=np.concatenate(W),
        wr=w,
        outline=O,
        d0=d0,
        d1=d1,
        z0=z0,
        z1=z1,
        n=int(n),
        area=area * (180 / np.pi) ** 2,
        spacing=s,
    )


if __name__ == '__main__':
    if sys.argv[1] == 'reduce':
        for k in sys.argv[3:] or ('SDSS', 'BGS20', 'FAINT', 'BGS', 'BOSS', 'LRG', 'ELG'):
            save(
                sys.argv[2],
                k,
                *(
                    sdss(sys.argv[2])
                    if k == 'SDSS'
                    else (
                        boss(sys.argv[2])
                        if k == 'BOSS'
                        else (
                            faint(sys.argv[2])
                            if k == 'FAINT'
                            else desi(sys.argv[2], k, keep=luminous(sys.argv[2]) if k == 'BGS20' else None)
                        )
                    )
                ),
            )
    if sys.argv[1] == 'magnitudes':
        magnitudes(sys.argv[2])
    if sys.argv[1] == 'show':
        for name in SLICES:
            for cap in CAPS:
                try:
                    p = load(name, cap, sys.argv[2])
                except FileNotFoundError:
                    continue
                w = p.wg
                print(
                    '%-8s %s: %7d galaxies in the slice, %7d with the margins, effective %.2f, %4.1f lattice points each, %5.0f deg2, spacing %.2f Mpc/h, density %.2e'
                    % (
                        name,
                        cap,
                        p.n,
                        len(p.g),
                        w.sum() ** 2 / (w**2).sum() / len(w),
                        len(p.r) / len(p.g),
                        p.area,
                        p.spacing,
                        p.spacing**-3,
                    ),
                    flush=True,
                )
