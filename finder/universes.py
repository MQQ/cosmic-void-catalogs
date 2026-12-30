"""Do growth.py's numbers come back from a truly different universe? The changed mocks (mocks.VARIANTS) change one thing at a time. Here everything changes at once: the AbacusSummit simulations c001 (matter density 0.276),
c002 (dark energy that fades, w0 = -0.7 and wa = -0.5, matter density 0.363), c003 (more light particles, 0.297) and c004 (as the assumed one, c000, but 7% smoother). Red galaxies are put into their halos by one recipe, DESI's red
galaxies of DR1 are cut out of them, with their redshifts as an observer there sees them, and the finder and growth.py read these surveys as they read a real one. The same with c000 says what to expect.

    python universes.py make 1 0 0.800 /data        c001, phase 0, at z = 0.8 (LRG2; 0.500 for LRG1): the galaxies, and how fast they stream (beta)  -> /data/universes/c001_ph000_z0.800.npz. Needs the environment abacus
    python job.py c001 12 <work> /data novide       phase 1 seen by observer 2 (six phases, four observers each). ONLY=LRG1,LRG2                   -> /data/mocks/c001/0012
    python universes.py show /data                  what growth.py finds, against the truth
    python universes.py recipe /data                the assumed universe (c000), but galaxies placed by our recipes instead of DESI's: how much does it matter how the galaxies sit in their halos?

For the last one there are also galaxies like DESI's bright ones down to M_r = -20 (BGS20), at z = 0.2, placed as SDSS found them to sit in halos (arXiv:1005.2413, table 3). These (c000s)
cluster as DESI's own mocks do, 12% less (in power) than the real ones. With more of them in heavy halos (more = 10 instead of 14) they cluster like the real ones (c000).

A halo catalog is 75 GB. Only the seven columns that are needed are fetched, 10 GB."""

import os
import sys
import re
import struct
import time
import urllib.request
import numpy as np

URL = 'https://data.desi.lbl.gov/public/cosmosim/AbacusSummit/AbacusSummit_base_c%03d_ph%03d/halos/z%s/halo_info/halo_info_%03d.asdf'
L = 2000.0
# how galaxies sit in halos. One in the middle of most halos above a mass M, with this scatter (in log10). In those above first x M there are ((mass - first M) / (more M))^slope others. M follows from the density, in (h/Mpc)^3, which must be higher than DESI has anywhere
RECIPES = {
    'LRG': dict(
        density=7e-4,
        scatter=0.2,
        first=0.55,
        more=14.0,
        slope=1.07,
        least=1.2e12,
        outputs=(('0.500', 0.4, 0.6), ('0.800', 0.6, 0.9)),
    ),
    'BOSS': dict(
        density=4.2e-4,
        scatter=0.25,
        first=1.1,
        more=12.0,
        slope=0.9,
        least=2e12,
        outputs=(('0.400', 0.2, 0.5), ('0.650', 0.5, 0.75)),
    ),
    'BGS20': dict(
        density=6.6e-3,
        scatter=0.177,
        first=3.31,
        more=10.0,
        slope=1.0,
        least=1.5e11,
        outputs=(('0.200', 0.02, 0.24),),
    ),
}
SDSS = dict(more=14.1)
SEEN = {k: (q['outputs'][0][1], q['outputs'][-1][2]) for k, q in RECIPES.items()}
KIND = {o[0]: k for k, q in RECIPES.items() for o in q['outputs']}
MEAN = {'0.200': 0.182, '0.400': 0.385, '0.500': 0.515, '0.650': 0.627, '0.800': 0.707}
COLUMNS = ('N', 'x_L2com', 'v_L2com', 'sigmav3d_L2com', 'r100_L2com', 'r25_L2com_i16', 'r98_L2com_i16')
PHASES, VIEWS = range(6), range(4)


def part(url, a, b):
    """bytes a to b of a file on the server. a below 0: the last ones"""
    for t in range(10):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(
                    url, headers={'Range': 'bytes=%s' % (a if a < 0 else '%d-%d' % (a, b - 1))}
                ),
                timeout=300,
            ).read()
        except Exception as e:
            err = e
            time.sleep(5 * (t + 1))
    raise err


def halos(job):
    """the halos above least (solar masses / h) of one of the 34 files: mass, place and speed (Mpc/h, km/s), random speeds inside, and the radii that hold 25% and 98% of the matter"""
    import abacusnbody.data.asdf as A

    url, least = job
    h = part(url, 0, 100000)
    t = h[: h.find(b'\n...')].decode('latin1')
    e = part(url, -20000, 0)
    at = [int(q) for q in re.findall(rb'- (\d+)', e[e.find(b'BLOCK INDEX') :])]
    num = lambda k: float(re.search(r'\n  %s: (\S+)' % k, t).group(1))
    c = {}
    for k in COLUMNS:
        s, kind = re.search(
            r'\n  %s: !core/ndarray-1.0.0\n    source: (\d+)\n    datatype: (\w+)' % k, t
        ).groups()
        s = int(s)
        b = part(url, at[s], at[s + 1])
        n = struct.unpack('>H', b[4:6])[0]
        used, size = struct.unpack('>QQ', b[22:38])
        out = np.empty(size, 'u1')
        assert b[:4] == b'\xd3BLK' and b[10:14] == b'blsc'
        A.BloscCompressor().decompress([b[6 + n : 6 + n + used]], memoryview(out))
        c[k] = out.view(kind)
    m = c['N'] * num('ParticleMassHMsun')
    q = m > least
    three = lambda x: x.reshape(-1, 3)[q]
    r = c['r100_L2com'][q] * L / 32000
    return (
        m[q].astype('f4'),
        (three(c['x_L2com']) * L).astype('f4'),
        (three(c['v_L2com']) * num('VelZSpace_to_kms')).astype('f4'),
        (c['sigmav3d_L2com'][q] * num('VelZSpace_to_kms')).astype('f4'),
        (c['r25_L2com_i16'][q] * r).astype('f4'),
        (c['r98_L2com_i16'][q] * r).astype('f4'),
        {
            k: num(k)
            for k in ('Omega_M', 'w0', 'wa', 'Redshift', 'CoordinateDistanceHMpc', 'ParticleMassHMsun')
        },
    )


def populate(M, x, v, s, r25, r98, rng, q=RECIPES['LRG']):
    """galaxies in halos by the recipe q. The mass is set so that all universes have the same number of galaxies"""
    from scipy.special import erfc

    lm = np.log10(M)
    one = lambda m, a=lm: 0.5 * erfc((m - a) / q['scatter'] / 2**0.5)
    more = (
        lambda m, a=lm: one(m, a)
        * np.clip((10**a - q['first'] * 10**m) / (q['more'] * 10**m), 0, None) ** q['slope']
    )
    n, e = np.histogram(lm, 3000)
    c = (e[1:] + e[:-1]) / 2
    lo, hi = 10.5, 15.0
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if (n * (one(m, c) + more(m, c))).sum() > q['density'] * L**3 else (lo, m)
    i = np.flatnonzero(rng.random(len(M)) < one(m))
    j = np.repeat(np.arange(len(M)), rng.poisson(more(m)))
    y = np.geomspace(1e-4, 100, 4000)
    mass = np.log1p(y) - y / (1 + y)
    con = np.linspace(1, 60, 400)
    half = np.array(
        [np.interp(0.25 * np.interp(k, y, mass), mass, y) / k for k in con]
    )  # halos as in Navarro, Frenk & White: their concentration from the two radii
    k = np.interp((r25 / r98)[j], half[::-1], con[::-1])
    r = np.interp(rng.random(len(j)) * np.interp(k, y, mass), mass, y) / k * r98[j]
    d = rng.normal(size=(len(j), 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    u = lambda a, f: v[a] + rng.normal(size=(len(a), 3)) * (f * s[a] / 3**0.5)[:, None]
    print(
        'halos above %.2e solar masses / h have a red galaxy, %d galaxies, %.3f of them not in the middle'
        % (10**m, len(i) + len(j), len(j) / (len(i) + len(j))),
        flush=True,
    )
    return np.concatenate([x[i], x[j] + r[:, None] * d]).astype('f4'), np.concatenate(
        [u(i, 0.2), u(j, 1.0)]
    ).astype('f4')


def E(z, om, w0=-1.0, wa=0.0):
    return np.sqrt(
        om * (1 + z) ** 3 + (1 - om) * (1 + z) ** (3 * (1 + w0 + wa)) * np.exp(-3 * wa * z / (1 + z))
    )


def distance(z, *c):
    g = np.linspace(0, 3, 30001)
    d = 2997.92458 / E(g, *c)
    return np.interp(z, g, np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(g))])


def ratio(z, *c):
    return distance(z, *c) * E(z, *c) / 2997.92458  # F_AP = D_M / D_H


def power(x, n=400):
    """of galaxies in the whole box, in bins of 0.01 h/Mpc, without the noise"""
    from scipy import fft

    g = np.zeros(n**3)
    q = x / L % 1 * n
    i = np.floor(q).astype(int)
    f = q - i
    for a in range(8):
        b = [(a >> k) & 1 for k in range(3)]
        w = np.prod([f[:, k] if b[k] else 1 - f[:, k] for k in range(3)], 0)
        g += np.bincount(np.ravel_multi_index([(i[:, k] + b[k]) % n for k in range(3)], (n,) * 3), w, n**3)
    d = fft.rfftn(g.reshape(n, n, n).astype('f4') / g.mean() - 1, workers=8) / n**3
    k = np.fft.fftfreq(n, L / n / 2 / np.pi)
    kz = np.fft.rfftfreq(n, L / n / 2 / np.pi)
    s = lambda q: np.sinc(q * L / n / 2 / np.pi) ** 2
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None] ** 2)
    p = np.abs(d) ** 2 / (s(k)[:, None, None] * s(k)[None, :, None] * s(kz)[None, None]) ** 2
    w = np.where((kz == 0) | (kz == kz.max()), 1.0, 2.0)[None, None] * np.ones_like(kk)
    b = (kk / 0.01).astype(int).ravel()
    return np.bincount(b, (p * w).ravel())[:20] / np.bincount(b, w.ravel())[:20] * L**3 - L**3 / len(x)


def make(c, p, z, folder):
    from concurrent.futures import ThreadPoolExecutor

    t = time.time()
    f = folder + '/universes/c%03d_ph%03d_z%s' % (c, p, z)
    os.makedirs(folder + '/universes', exist_ok=True)
    k = os.environ.get('HALOS', '') + '/c%03d_ph%03d_z%s.npz' % (c, p, z)
    if os.path.exists(k):
        q = np.load(k)
        H = [q['h%d' % i] for i in range(6)]
        cos = tuple(q['cosmology'])
    else:
        with ThreadPoolExecutor(4) as ex:
            H = list(ex.map(halos, [(URL % (c, p, z, i), RECIPES[KIND[z]]['least']) for i in range(34)]))
        h = H[0][-1]
        cos = (h['Omega_M'], h['w0'], h['wa'])
        H = [np.concatenate([q[i] for q in H]) for i in range(6)]
        print(
            'c%03d phase %d z = %s: %d halos, %.0f s | matter density %.4f, w0 %.2f, wa %.2f, distance %.1f, by the simulation %.1f'
            % (
                c,
                p,
                z,
                len(H[0]),
                time.time() - t,
                *cos,
                distance(h['Redshift'], *cos),
                h['CoordinateDistanceHMpc'],
            ),
            flush=True,
        )
        if 'HALOS' in os.environ:
            np.savez(k, cosmology=np.array(cos), **{'h%d' % i: x for i, x in enumerate(H)})
    if KIND[z] == 'BGS20':
        x, v = populate(*H, np.random.default_rng([c, p, 20]), RECIPES['BGS20'] | SDSS)
        g = f.replace('c%03d_' % c, 'c%03ds_' % c)
        np.savez(g + '.tmp.npz', x=x, v=v, cosmology=np.array(cos), power=power(x))
        os.rename(g + '.tmp.npz', g + '.npz')
    x, v = populate(*H, np.random.default_rng([c, p, int(float(z) * 10)]), RECIPES[KIND[z]])
    zs = MEAN[z]
    P = power(x)
    R = np.array(
        [
            power(x + np.eye(3, dtype='f4')[a] * v[:, a : a + 1] * (1 + zs) / 100 / E(zs, *cos))
            for a in range(3)
        ]
    )
    k = slice(2, 8)
    q = (R[:, k] / P[k]).mean()
    beta = (-2 / 3 + (4 / 9 + 0.8 * (q - 1)) ** 0.5) / 0.4  # Kaiser: 1 + 2 beta / 3 + beta^2 / 5
    np.savez(f + '.tmp.npz', x=x, v=v, cosmology=np.array(cos), power=P, squashed=R, beta=beta, z=zs)
    os.rename(f + '.tmp.npz', f + '.npz')
    print(
        '  beta %.4f at z = %.3f, power at 0.05 h/Mpc %.0f, %.0f s' % (beta, zs, P[5], time.time() - t),
        flush=True,
    )


def frame(p, view):
    """how the survey of one observer is turned and shifted in the box: a galaxy at x (box, -1000 to 1000) is seen at (x + shift) @ turn.T"""
    from scipy.spatial.transform import Rotation

    return (
        Rotation.random(random_state=np.random.RandomState(100 * p + view)).as_matrix(),
        np.random.default_rng([p, view, 5]).random(3) * L,
    )


def survey(which, i, folder, kind='LRG', variant=''):
    """one kind of DESI DR1's galaxies as an observer in this universe sees them: both caps' lists (ra, dec, z, weight) and the sky. variant: the galaxies' motions slower, faster or hotter, as in mocks.VARIANTS"""
    import healpy as hp
    from mocks import VARIANTS
    from surveys import CAPS, NPIX, halves, pixel, sky

    recipe = RECIPES[kind]
    p, view = divmod(i, 10)
    S = [np.load(folder + '/small/%s_%s.npz' % (kind, c)) for c in CAPS]
    place = [s['place'].astype('f8') for s in S]
    f = np.median(np.concatenate([m[m > 0] for m in place]))
    e = np.linspace(*SEEN[kind], 51)
    mid = (e[1:] + e[:-1]) / 2
    need = np.convolve(
        np.pad(np.histogram(np.concatenate([s['g'][2] for s in S]).astype('f8'), e)[0], 2, 'edge'),
        np.ones(5) / 5,
        'valid',
    )
    rng = np.random.default_rng([p, view, 5])
    rng.random(3)
    turn, shift = frame(p, view)
    out = [[] for _ in CAPS]
    change = VARIANTS.get(variant, {})
    own = np.random.default_rng([p, view, 11])
    for o, a, b in recipe['outputs']:
        q = np.load(folder + '/universes/%s_ph%03d_z%s.npz' % (which, p, o))
        c = tuple(q['cosmology'])
        x0 = (q['x'] + shift + L / 2) % L - L / 2
        v = q['v']
        zz = np.linspace(0, 1.2, 12001)
        dd = distance(zz, *c)
        lo, hi = np.interp([a - 0.02, b + 0.02], zz, dd)
        have = (
            recipe['density']
            * np.diff(distance(e, *c) ** 3)
            / 3
            * 4
            * np.pi
            / NPIX
            * sum(m.sum() for m in place)
            / f
        )
        keep = need / have
        for n in np.ndindex(3, 3, 3):
            x = x0 + (np.array(n) - 1) * L
            d = np.sqrt((x**2).sum(1))
            k = np.flatnonzero((d > lo) & (d < hi))
            if not len(k):
                continue
            u = (x[k] * v[k]).sum(1) / d[k] * change.get('v', 1.0) + (
                own.normal(0, change['hot'], len(k)) if 'hot' in change else 0.0
            )
            z = np.interp(d[k], dd, zz)
            z = z + (1 + z) * u / 299792.458
            ra, dec, _ = sky(x[k] @ turn.T)
            s = pixel(ra, dec)
            t = rng.random(len(k)) * f
            in_ = (z > a) & (z < b)
            m = np.interp(z, mid, keep)
            for j in range(2):
                y = in_ & (t < place[j][s] * m)
                out[j].append(np.stack([ra[y], dec[y], z[y], np.ones(y.sum())]))
        r = (mid > a) & (mid < b)
        print(
            '%s %d z = %s: at most %.2f of the galaxies are needed'
            % (which, i, o, (keep[r] * max(m.max() for m in place) / f).max()),
            flush=True,
        )
    return [list(np.concatenate(q, 1)) for q in out], place, halves()


def numbers(w, i, n, folder):
    """of the voids clear of the edges, large and small: how many, their typical radius, and the galaxies within 20 Mpc/h of their centres over the number expected"""
    import growth
    from astropy.table import Table

    out = []
    for k in ('large', 'small'):
        t = [Table.read(growth.where(w, i, folder) + '/%s_%s_%s.fits' % (n, c, k)) for c in ('NGC', 'SGC')]
        g = lambda c: np.concatenate([np.asarray(q[c], 'f8')[np.asarray(q['clear'])] for q in t])
        r = g('r_half')
        out += [len(r), np.nanmedian(r), g('w20').sum() / g('e20').sum()]
    return np.array(out)


def show(folder):
    import growth

    W = ['c%03d' % c for c in range(5)]
    for n, o in (('LRG1', '0.500'), ('LRG2', '0.800')):
        S = growth.Sample(n, folder)
        there = [
            p
            for p in PHASES
            if all(os.path.exists(folder + '/universes/%s_ph%03d_z%s.npz' % (w, p, o)) for w in W)
        ]
        ids = [10 * p + v for p in there for v in VIEWS]
        r = growth.Reader(S, growth.CHOICES['main'])
        err = r.error(r.scatter())
        X = {}
        for w in W:
            X[w] = {
                i: growth.vector(growth.grab((w, i, n, folder)), r.q)
                for i in ids
                if all(
                    os.path.exists(growth.where(w, i, folder) + '/%s_NGC_%s.npz' % (n, k))
                    for k in growth.KINDS
                )
            }
        B = {w: {p: np.load(folder + '/universes/%s_ph%03d_z%s.npz' % (w, p, o)) for p in there} for w in W}
        ref = np.mean(list(X['c000'].values()), 0)
        print(
            '--- %s, z = %.3f. One survey: b ± %.3f, e ± %.4f. c000 of this recipe, read with the official mocks: b %.3f, e %+.4f'
            % (n, S.z, err[0], err[1], *r(ref, r.mean)[0][:2])
        )
        for w in W[1:]:
            q = B[w][there[0]]
            c = tuple(q['cosmology'])
            c0 = tuple(B['c000'][there[0]]['cosmology'])
            e = ratio(S.z, *c) / ratio(S.z, *c0) - 1
            a = distance(S.z, *c0) / distance(S.z, *c) - 1
            b = np.mean([float(B[w][p]['beta']) / float(B['c000'][p]['beta']) for p in there])
            pw = np.mean([(B[w][p]['power'] / B['c000'][p]['power'])[2:8].mean() for p in there])
            D = {}
            for i in X[w]:
                D.setdefault(i // 10, []).append(r(X[w][i], ref)[0] - r(X['c000'][i], ref)[0])
            D = np.array([np.mean(v, 0) for v in D.values()])
            m, s = D.mean(0), D.std(0, ddof=1) / len(D) ** 0.5
            bent = np.mean(
                [r(X[w][i], ref, bend=True)[0] - r(X['c000'][i], ref, bend=True)[0] for i in X[w]], 0
            )
            V = {}
            [
                V.setdefault(i // 10, []).append(numbers(w, i, n, folder) / numbers('c000', i, n, folder))
                for i in X[w]
            ]
            V = np.array([np.mean(v, 0) for v in V.values()])
            vm, vs = V.mean(0), V.std(0, ddof=1) / len(V) ** 0.5
            print(
                '%s: matter density %.3f, w0 %.2f, wa %.2f | b %.3f ± %.3f, truth %.3f | e %+.4f ± %.4f, truth %+.4f | w %+.3f, a %+.4f ± %.4f (truth %+.4f), h %+.2f | with bent answers b %.3f, e %+.4f | power of the galaxies over that of c000 %.3f | %d surveys'
                % (
                    w,
                    *c,
                    1 + m[0],
                    s[0],
                    b,
                    m[1],
                    s[1],
                    e,
                    m[2],
                    m[3],
                    s[3],
                    a,
                    m[4],
                    1 + bent[0],
                    bent[1],
                    pw,
                    len(X[w]),
                ),
                flush=True,
            )
            print(
                '      voids over those of c000: '
                + ' | '.join(
                    '%s: number %.3f ± %.3f, radius %.3f ± %.3f, galaxies inside %.3f ± %.3f'
                    % (k, *np.c_[vm, vs][3 * j : 3 * j + 3].ravel())
                    for j, k in enumerate(('large', 'small'))
                ),
                flush=True,
            )


def clustering(folder, n, w):
    """of the real galaxies over that of the surveys w (power, 15 to 65 Mpc/h, from fields.py), and its error"""
    import glob
    import cosmology
    import growth

    rd = lambda v: [
        dict(np.load(f)) for f in sorted(glob.glob(folder + '/fields/%s/*.npz' % v)) if '.tmp' not in f
    ]
    xi = lambda q: (lambda g: sum(q[k] for k in g) / sum(q[k.replace('pairs', 'expected')] for k in g))(
        [k for k in ('%s_%s_pairs00' % (n, c) for c in growth.CAPS) if k in q]
    )[cosmology.R]
    (x,) = map(xi, rd('real'))
    S, F = (
        np.array([xi(q) for q in rd(v) if any(k.startswith(n + '_') for k in q)])
        for v in (w, 'patchy' if n.startswith('BOSS') else 'abacus' if n in ('SDSS', 'BGS20') else 'ez')
    )
    m = S.mean(0)
    C = np.cov(F.T)
    d = np.sqrt(np.diag(C))
    C = np.linalg.inv((0.8 * C / np.outer(d, d) + 0.2 * np.eye(len(d))) * np.outer(d, d))
    fit = lambda y, t: (y @ C @ t) / (t @ C @ t)
    return fit(x, m), np.std([fit(y, F.mean(0)) for y in F], ddof=1) * (1 + 1 / len(S)) ** 0.5, x / m, len(S)


def recipe(folder):
    import growth
    import cosmology
    import glob

    os.environ['RULER'] = (
        'old'  # against the first rulers: DESI's mocks, and for BOSS the stand-in made of them
    )
    for n, w in (
        ('BGS20', 'c000'),
        ('BGS20', 'c000s'),
        ('BOSS1', 'c000'),
        ('BOSS2', 'c000'),
        ('LRG1', 'c000'),
        ('LRG2', 'c000'),
    ):
        if n not in os.environ.get('ONLY', n).split(','):
            continue
        S = growth.Sample(n, folder)
        r = growth.Reader(S, growth.CHOICES['main'])
        err = r.error(r.scatter())
        ids = [10 * p + v for p in PHASES for v in VIEWS]
        ids = [
            i
            for i in ids
            if all(
                os.path.exists(growth.where(w, i, folder) + '/%s_NGC_%s.npz' % (n, k)) for k in growth.KINDS
            )
        ]
        X = {i: growth.vector(growth.grab((w, i, n, folder)), r.q) for i in ids}
        if not X:
            continue
        m = np.mean(list(X.values()), 0)
        D = {}
        [D.setdefault(i // 10, []).append(r(x)[0]) for i, x in X.items()]
        D = np.array([np.mean(v, 0) for v in D.values()])
        real = growth.vector(growth.grab(('real', 0, n, folder)), r.q)
        names = r.names
        own = D.std(0, ddof=1) / len(D) ** 0.5
        old = 0 if growth.base(n) == 'abacus' else 1
        print('--- %s, z = %.3f, %d surveys of %s with galaxies placed by our recipe' % (n, S.z, len(X), w))
        print(
            '  read with %s: ' % ("the stand-in" if old else "DESI's own mocks")
            + growth.line(names, D.mean(0), own)
        )
        print(
            '  the real survey, read with %s: ' % ("the stand-in" if old else "DESI's own mocks")
            + growth.line(names, r(real)[0], err)
            + ' | what is left %.0f' % r.left(real)[0]
        )
        q = r(real, m)[0]
        print(
            '  the real survey, read with these surveys:    '
            + growth.line(names, q, err)
            + ' | what is left %.0f' % r.left(real, m)[0]
        )
        o = [
            o
            for o, a, b in RECIPES['BGS20' if n == 'BGS20' else n[:4] if n[:4] == 'BOSS' else 'LRG'][
                'outputs'
            ]
            if a < S.z < b
        ][0]
        if glob.glob(folder + '/fields/%s/*.npz' % w) and w == 'c000':
            c, sc, by, k = clustering(folder, n, w)
            beta = np.mean(
                [
                    float(np.load(f)['beta'])
                    for f in glob.glob(folder + '/universes/%s_ph00?_z%s.npz' % (w, o))
                ]
            )
            s = float(o)
            K = cosmology.kaiser
            f = (
                lambda b, c=c: b
                * cosmology.fs8(s)
                * cosmology.aH(s)
                / cosmology.aH(S.z)
                * np.sqrt(c * K(beta) / K(b * beta))
            )
            std = cosmology.fs8(S.z)
            F = float(np.ravel(f(q[0]))[0])
            sF = np.hypot(float(np.ravel(f(q[0] + err[0]) - f(q[0] - err[0]))[0]) / 2, F * sc / c / 2)
            std = float(np.ravel(std)[0])
            print(
                '  the real galaxies cluster (power) %.3f ± %.3f as much as those of %d of these surveys, by distance %s | beta %.3f | f sigma8 %.3f ± %.3f, over the standard model %.3f ± %.3f'
                % (c, sc, k, ' '.join('%.2f' % y for y in by), beta, F, sF, F / std, sF / std)
            )
        V = np.array([numbers(w, i, n, folder) for i in X])
        A = np.array(
            [
                numbers('patchy' if old else 'abacus', i, n, folder)
                for i in (range(1, 101) if old else S.S[''])
            ]
        )
        q = numbers('real', 0, n, folder)
        print(
            '  voids, number, radius, galaxies inside, large then small: real %s | over %s mocks %s | over these %s'
            % tuple(
                ' '.join('%.3f' % y for y in x) if not isinstance(x, str) else x
                for x in (q, "BOSS's own" if old else "DESI's", q / A.mean(0), q / V.mean(0))
            ),
            flush=True,
        )


if __name__ == '__main__':
    if sys.argv[1] == 'recipe':
        recipe(sys.argv[2])
    if sys.argv[1] == 'make':
        make(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    if sys.argv[1] == 'show':
        show(sys.argv[2])
