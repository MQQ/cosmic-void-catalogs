"""Our own surveys: galaxies put into the halos of the AbacusSummit simulations by our recipes, and seen as each real survey would see them. They say what to expect of the real voids, for all samples in the same way, and how much
the answer depends on what nobody knows exactly: how galaxies sit in their halos, and what universe this is.

    python recipes.py compare /data                  how strongly the real galaxies cluster over those of our surveys r00 (after fields.py)
    python recipes.py aim BOSS 0.650 1.02            the galaxies of r00 must cluster 1.02 times as strongly as so far
    python recipes.py tune r00-r14 /data             finds for each recipe the two numbers that give the real galaxies' density and clustering (phase 0)      -> recipes.json, which is part of the repository
    python recipes.py fetch c000 0-5                 keeps the halos of these phases in HALOS (30 GB each), if they are needed more than once
    python recipes.py make r00-r14 7 /data           what four observers in phase 7 see, for these recipes and all samples (ONLY=BOSS,LRG)                     -> $SURVEYS/r00/0070_BOSS.npz ...
    python recipes.py make w115 0 /data              the recipe r00 in another universe, here c115. Tunes it first
    python recipes.py make d01-d07 0 /data           r00 again, with other random numbers: the same halos, other galaxies. What chance alone does
    python job.py r07 12 <work> /data novide         the voids in the survey that observer 2 sees in phase 1                                                   -> /data/mocks/r07/0012

r00 is our best guess: the numbers that DESI and SDSS found for these galaxies. r01 to r14 each change one thing, down and up in turn, by about twice what is known: see CHANGES. All recipes have the same density of
galaxies, and the threshold of mass and the number of satellites are set so that the galaxies cluster like the real ones. All use the same random numbers, halo by halo, so that two recipes differ by the recipe and not by
chance. A halo catalog is 75 GB, of which the seven columns that we need are 10 GB. tune and make need the environment abacus. SURVEYS and HALOS in the environment: folders for the surveys (0.15 GB each) and, with KEEP=1, for the halos.
"""

import os
import sys
import json
import math
import time
import numpy as np
import numba as nb
from universes import L, E, distance, frame, halos, URL

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('SURVEYS', '/ram/surveys')
HALOS = os.environ.get('HALOS', '/ram/halos')

# The galaxies: which simulation output they come from, the redshifts they are used for, and the recipe. One galaxy in the middle of most halos above a mass M, with this scatter (in log10). In those above first x M there are
# ((mass - first M) / (more M))^slope satellites. middle and speed: random speeds of the central galaxy and of the satellites, over those of the matter in the halo. SDSS and BGS20: arXiv:1005.2413 (table 3) and 1505.07861.
# like: these are the same galaxies, so they must cluster as they do in that recipe, whose clustering was measured much better. More of them are made than there are (6.8e-3), because some places on the sky need more than their share
# BGS: the same, brighter. BOSS: 1407.4811. LRG: arXiv:2306.06314 (tables 3 and 4). ELG: arXiv:2306.06319 (table 3): galaxies in halos around a mass M, with a tail to larger ones, and satellites only where there is one in the middle
RED = dict(density=7e-4, least=1.0e12)
TRACERS = {
    ('SDSS', '0.100'): dict(
        z=(0.02, 0.106),
        density=8.5e-3,
        least=1.5e11,
        scatter=0.18,
        first=3.3,
        more=10.0,
        slope=1.0,
        middle=0.2,
        speed=1.0,
        like=('BGS20', '0.200'),
    ),
    ('BGS20', '0.200'): dict(
        z=(0.02, 0.24),
        density=6.6e-3,
        least=1.5e11,
        scatter=0.18,
        first=3.3,
        more=10.0,
        slope=1.0,
        middle=0.2,
        speed=1.0,
    ),
    ('BGS', '0.300'): dict(
        z=(0.1, 0.4),
        density=1.0e-3,
        least=8e11,
        scatter=0.3,
        first=1.5,
        more=11.0,
        slope=1.05,
        middle=0.25,
        speed=0.9,
    ),
    ('BOSS', '0.400'): dict(
        z=(0.2, 0.5),
        density=4.2e-4,
        least=2e12,
        scatter=0.25,
        first=1.1,
        more=12.0,
        slope=1.0,
        middle=0.25,
        speed=0.9,
    ),
    ('BOSS', '0.650'): dict(
        z=(0.5, 0.75),
        density=4.2e-4,
        least=2e12,
        scatter=0.25,
        first=1.1,
        more=12.0,
        slope=1.0,
        middle=0.25,
        speed=0.9,
    ),
    ('LRG', '0.500'): dict(
        z=(0.4, 0.6), **RED, scatter=0.21, first=1.0, more=12.0, slope=1.07, middle=0.33, speed=0.8
    ),
    ('LRG', '0.725'): dict(
        z=(0.6, 0.8), **RED, scatter=0.15, first=0.6, more=12.0, slope=1.15, middle=0.19, speed=0.95
    ),
    ('LRG', '0.950'): dict(
        z=(0.8, 1.1),
        **RED,
        scatter=0.37,
        first=0.74,
        more=11.7,
        slope=0.91,
        middle=0.19,
        speed=0.95,
        widest=0.45,
    ),  # with a wider scatter these can't cluster as strongly as they do
    ('ELG', '0.950'): dict(
        z=(0.8, 1.2),
        density=1.5e-3,
        least=1.5e11,
        scatter=0.39,
        tail=4.5,
        M=11.64,
        first=0.355,
        more=83.0,
        slope=0.91,
        middle=0.19,
        speed=1.34,
    ),
}
SEEN = {}
for (k, _), q in TRACERS.items():
    SEEN[k] = (min(q['z'][0], SEEN.get(k, (9, 0))[0]), max(q['z'][1], SEEN.get(k, (9, 0))[1]))
CHANGES = [
    None,
    ('scatter', lambda x: x / 2.5),
    ('scatter', lambda x: x + 0.25),
    ('first', lambda x: x * 0.3),
    ('first', lambda x: x * 2.5),
    ('slope', lambda x: x - 0.2),
    ('slope', lambda x: x + 0.2),
    ('speed', lambda x: x * 0.8),
    ('speed', lambda x: x * 1.2),
    ('middle', lambda x: 0.0),
    ('middle', lambda x: x + 0.2),
    ('crowd', lambda x: -0.06),
    ('crowd', lambda x: 0.06),
    ('tight', lambda x: 0.5),
    ('tight', lambda x: 2.0),
]


def changed(q, j):
    n, f = CHANGES[j]
    return n, (
        min(f(q[n]), q.get('widest', 9.0)) if n == 'scatter' else f(q[n])
    )  # what r01 to r14 change in the recipe q, and to what


def base(r):
    return r if r[0] == 'r' else 'r00'


def hidden(r):
    import sealed

    return sealed.truth()[r]  # u01 to u12: universes and recipes that nobody knows (sealed.py)


def universe(r):
    return int(r[1:]) if r[0] == 'w' else hidden(r)['universe'] if r[0] == 'u' else 0


def numbers_of(name):
    a, _, b = name.partition('-')
    return [a] if not b else [a[0] + '%02d' % i for i in range(int(a[1:]), int(b[1:]) + 1)]


def recipe(r, key):
    """the recipe r for one kind of galaxies, with the numbers that tune found"""
    q = dict(dict(crowd=0.0, tight=1.0, tail=0.0, share=1.0), **TRACERS[key])
    j = int(base(r)[1:])
    if j:
        n, y = changed(q, j)
        q[n] = y
    if r[0] == 'u':
        import sealed

        return sealed.recipe(r, key, q, changed)
    f = HERE + '/recipes.json'
    t = json.load(open(f)) if os.path.exists(f) else {}
    return q | t.get('%s %s %s' % (r, *key), t.get('%s %s %s' % (base(r), *key), {}) if r[0] in 'wd' else {})


# ---------------------------------------------------------------- galaxies in halos


@nb.njit
def _next(s):
    """the next random number between 0 and 1 (splitmix64), from the state s"""
    s = s + np.uint64(0x9E3779B97F4A7C15)
    z = s
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return s, ((z >> np.uint64(11)) + 0.5) * 2.0**-53


@nb.njit
def _bell(s):
    s, a = _next(s)
    s, b = _next(s)
    r = np.sqrt(-2 * np.log(a))
    return s, r * np.cos(2 * np.pi * b), r * np.sin(2 * np.pi * b)


@nb.njit
def _mean(lm, m, scatter, tail, share, slope, first, more, top):
    """the expected number of galaxies in the middle, and of satellites, of a halo with log10 mass lm. more in units of the threshold"""
    if tail > 0:
        u = (lm - m) / scatter
        one = share * np.exp(-0.5 * u * u) * (1 + math.erf(tail * u / 2**0.5)) / top
        w = 1.0
    else:
        one = share * 0.5 * math.erfc((m - lm) / scatter / 2**0.5)
        w = one
    x = 10 ** (lm - m) - first
    return one, w * (x / more) ** slope if x > 0 else 0.0


@nb.njit(parallel=True, cache=True)
def _count(lm, shift, seed, p, cen, sat):
    m, scatter, tail, share, slope, first, more, top = p
    for i in nb.prange(len(lm)):
        s = np.uint64(seed) * np.uint64(0xD1342543DE82EF95) + np.uint64(i) * np.uint64(0x2545F4914F6CDD1D)
        s, u = _next(s)
        s, w = _next(s)
        one, mean = _mean(lm[i] - shift[i], m, scatter, tail, share, slope, first, more, top)
        cen[i] = u < one
        n = 0
        if mean > 0 and (
            tail == 0 or cen[i]
        ):  # for ELG: satellites only where there is a galaxy in the middle
            if mean < 30:
                q = np.exp(-mean)
                c = q
                while w > c and n < 400:
                    n += 1
                    q *= mean / n
                    c += q
            else:
                n = int(max(mean + np.sqrt(mean) * _bell(s)[1], 0) + 0.5)
        sat[i] = min(n, 30000)


@nb.njit(parallel=True, cache=True)
def _place(x, v, sig, r25, r98, seed, cen, sat, at, middle, speed, tight, con, half, y, mass, X, V, U):
    for i in nb.prange(len(cen)):
        if not cen[i] and not sat[i]:
            continue
        s = np.uint64(seed) * np.uint64(0x9FB21C651E98DF25) + np.uint64(i) * np.uint64(0x2545F4914F6CDD1D)
        k = at[i]
        d = sig[i] / 3**0.5
        for j in range(cen[i] + sat[i]):
            a = np.empty(6)
            for n in range(3):
                s, a[2 * n], a[2 * n + 1] = _bell(s)
            f = middle if j < cen[i] else speed
            r = 0.0
            if j >= cen[i]:  # halos as in Navarro, Frenk & White: their concentration from the two radii
                s, u = _next(s)
                c = (
                    np.interp(min(max(r25[i] / max(r98[i], 1e-6), half[-1]), half[0]), half[::-1], con[::-1])
                    * tight
                )
                r = np.interp(u * np.interp(c, y, mass), mass, y) / c * r98[i]
                h = np.sqrt(a[3] ** 2 + a[4] ** 2 + a[5] ** 2)
            for n in range(3):
                X[k, n] = x[i, n] + (r * a[3 + n] / h if r > 0 else 0.0)
                V[k, n] = v[i, n] + f * d * a[n]
            s, U[k] = _next(s)
            k += 1


Y = np.geomspace(1e-4, 200, 6000)
MASS = np.log1p(Y) - Y / (1 + Y)
CON = np.linspace(1, 60, 400)
HALF = np.array([np.interp(0.25 * np.interp(k, Y, MASS), MASS, Y) / k for k in CON])


def crowding(H, n=500, R=5.0):
    """for each halo the rank of the density around it among the halos of the same mass, from -0.5 (empty) to 0.5 (crowded)"""
    from scipy import fft

    lm, x = np.log10(H[0]), H[1]
    g = np.zeros(n**3, 'f4')
    i = np.floor(x / L * n).astype(np.int64) % n
    i = (i[:, 0] * n + i[:, 1]) * n + i[:, 2]
    g = np.bincount(i, H[0], n**3).reshape(n, n, n).astype('f4')
    k = 2 * np.pi * np.fft.fftfreq(n, L / n)
    kz = 2 * np.pi * np.fft.rfftfreq(n, L / n)
    d = fft.rfftn(g, workers=NT)
    d *= np.exp(-0.5 * R**2 * (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None] ** 2)).astype(
        'f4'
    )
    d = fft.irfftn(d, s=(n, n, n), workers=NT).ravel()[i]
    b = np.minimum(((lm - lm.min()) / 0.05).astype(np.int32), 80)
    o = np.lexsort((d, b))
    c = np.bincount(b)
    e = np.r_[0, np.cumsum(c)][b[o]]
    r = np.empty(len(lm), 'f4')
    r[o] = (np.arange(len(lm)) - e + 0.5) / c[b[o]] - 0.5
    return r


def threshold(lm, shift, q):
    """the mass M that gives the density. For the emission-line galaxies M is given, and the share of halos follows"""
    n, e = np.histogram(lm - shift, 4000)
    c = (e[1:] + e[:-1]) / 2

    def total(m, share):
        top = 1.0
        if q['tail'] > 0:
            u = np.linspace(-3, 5, 2000)
            top = max(np.exp(-0.5 * u * u) * (1 + np.array([math.erf(q['tail'] * a / 2**0.5) for a in u])))
        f = [_mean(a, m, q['scatter'], q['tail'], share, q['slope'], q['first'], q['more'], top) for a in c]
        return (n * np.array([a + b * (a if q['tail'] > 0 else 1.0) for a, b in f])).sum(), top

    if q['tail'] > 0:
        t, top = total(q['M'], 1.0)
        return q['M'], q['density'] * L**3 / t, top
    lo, hi = 10.5, 15.0
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if total(m, q['share'])[0] > q['density'] * L**3 else (lo, m)
    return m, q['share'], 1.0


def populate(H, q, seed, rank=None):
    """the galaxies of the recipe q in the halos H: places, speeds, and a random number for each"""
    lm = np.log10(H[0])
    shift = q['crowd'] * rank if q['crowd'] else np.zeros(len(lm), 'f4')
    m, share, top = threshold(lm, shift, q)
    cen, sat = np.zeros(len(lm), np.int64), np.zeros(len(lm), np.int64)
    _count(
        lm, shift, seed, (m, q['scatter'], q['tail'], share, q['slope'], q['first'], q['more'], top), cen, sat
    )
    n = cen + sat
    at = np.r_[0, np.cumsum(n)]
    X, V, U = np.empty((at[-1], 3), 'f4'), np.empty((at[-1], 3), 'f4'), np.empty(at[-1], 'f4')
    _place(
        H[1],
        H[2],
        H[3],
        H[4],
        H[5],
        seed,
        cen,
        sat,
        at,
        q['middle'],
        q['speed'],
        q['tight'],
        CON,
        HALF,
        Y,
        MASS,
        X,
        V,
        U,
    )
    return (
        X,
        V,
        U,
        dict(M=m, share=share, satellites=sat.sum() / n.sum(), mass=float((n * H[0]).sum() / n.sum())),
    )


NT = int(os.environ.get('NT', 8))


def sealed_():
    import sealed

    return sealed.FILE


LAST = {}


def fetched(c, p, z, least, secret=False):
    """the halos of one output: mass, place, speed, random speeds, and two radii. The last ones stay in memory"""
    from concurrent.futures import ThreadPoolExecutor
    from turns import turn

    if (c, p, z, least) in LAST:
        return LAST[c, p, z, least]
    LAST.clear()
    f = HALOS + '/c%03d_ph%03d_z%s.npz' % (c, p, z)
    os.makedirs(HALOS, exist_ok=True)
    if os.path.exists(f):
        q = np.load(f)
        LAST[c, p, z, least] = [q['h%d' % i] for i in range(6)], tuple(q['cosmology'])
        return LAST[c, p, z, least]
    with turn('net', 3), ThreadPoolExecutor(4) as ex:
        H = list(ex.map(halos, [(URL % (c, p, z, i), least) for i in range(34)]))
    h = H[0][-1]
    cos = (h['Omega_M'], h['w0'], h['wa'])
    H = [np.concatenate([q[i] for q in H]) for i in range(6)]
    LAST[c, p, z, least] = H, cos
    if os.environ.get('KEEP') and not secret:
        np.savez(f + '.tmp.npz', cosmology=np.array(cos), **{'h%d' % i: x for i, x in enumerate(H)})
        os.rename(f + '.tmp.npz', f)
    return H, cos


def outputs():
    o = {}
    [
        o.setdefault(z, []).append(k)
        for k, z in TRACERS
        if k in os.environ.get('ONLY', k).split(',') and z in os.environ.get('AT', z).split(',')
    ]
    return o  # AT=0.500,0.725: only these outputs, for tune and fetch


def seed(p, k, r='r00'):
    return 1000 * p + sum(map(ord, k)) + (1000003 * int(r[1:]) if r[0] == 'd' else 0)


@nb.njit(parallel=True, cache=True)
def _grid(x, dz, n, nt):
    """galaxies on a grid of n^3 cells, each shared among the eight nearest cells. dz: moves them along the third axis"""
    G = np.zeros((nt, n, n, n), np.float32)
    m = len(x)
    for t in nb.prange(nt):
        for i in range(t * m // nt, (t + 1) * m // nt):
            a = (x[i, 0] / L % 1.0) * n
            b = (x[i, 1] / L % 1.0) * n
            c = ((x[i, 2] + (dz[i] if len(dz) else 0.0)) / L % 1.0) * n
            j = int(a)
            k = int(b)
            l = int(c)
            a -= j
            b -= k
            c -= l
            j %= n
            k %= n
            l %= n
            J = (j + 1) % n
            K = (k + 1) % n
            M = (l + 1) % n
            G[t, j, k, l] += (1 - a) * (1 - b) * (1 - c)
            G[t, J, k, l] += a * (1 - b) * (1 - c)
            G[t, j, K, l] += (1 - a) * b * (1 - c)
            G[t, J, K, l] += a * b * (1 - c)
            G[t, j, k, M] += (1 - a) * (1 - b) * c
            G[t, J, k, M] += a * (1 - b) * c
            G[t, j, K, M] += (1 - a) * b * c
            G[t, J, K, M] += a * b * c
    return G


def power(x, dz=np.zeros(0, 'f4'), n=400):
    """as in universes.py: the power spectrum of galaxies in the whole box, in bins of 0.01 h/Mpc, without the noise"""
    from scipy import fft

    g = _grid(x, dz, n, min(NT, 8)).sum(0)
    d = fft.rfftn(g / g.mean(dtype='f8') - 1, workers=NT) / n**3
    k = np.fft.fftfreq(n, L / n / 2 / np.pi)
    kz = np.fft.rfftfreq(n, L / n / 2 / np.pi)
    s = lambda q: np.sinc(q * L / n / 2 / np.pi) ** 2
    near = np.abs(k) < 0.21
    nz = kz < 0.21
    d = d[near][:, near][:, :, nz]
    k, kz = k[near], kz[nz]
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None] ** 2)
    p = np.abs(d) ** 2 / (s(k)[:, None, None] * s(k)[None, :, None] * s(kz)[None, None]) ** 2
    w = np.where(kz == 0, 1.0, 2.0)[None, None] * np.ones_like(kk)
    b = (kk / 0.01).astype(int).ravel()
    return np.bincount(b, (p * w).ravel())[:20] / np.bincount(b, w.ravel())[:20] * L**3 - L**3 / len(x)


def squashed(X, V, cos, z):
    return power(X, V[:, 2] * np.float32((1 + z) / 100 / E(z, *cos)))


K = slice(2, 8)  # 0.02 to 0.08 h/Mpc
ASSUMED = (0.315192, -1.0, 0.0)


def observed(P, cos, z):
    """the power spectrum as we would measure it in a map with the assumed distances"""
    v = lambda c: (distance(z, *c) ** 2 * 2997.92458 / E(z, *c)) ** (1 / 3)
    a = v(ASSUMED) / v(cos)
    k = np.arange(20) * 0.01 + 0.005
    return np.exp(np.interp(np.log(a * k), np.log(k), np.log(np.maximum(P, 1e-3)))) * a**3


def _ring(ns, c, t):
    """as in surveys.py: the HEALPix pixel in ring order. c: cosine of the angle from the pole, t: longitude in quarter turns (0 to 4)"""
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


_ring = nb.njit(_ring)


@nb.njit(parallel=True, cache=True)
def _look(X, V, U, shift, S, turn, lo, hi, Z, D, a, b, place, mid, keep, at, out):
    """the galaxies that an observer sees with redshifts from a to b. S: for each copy of the box its place and a random number. at empty: counts them only, by part of the list and side of the Milky Way"""
    nt = 128
    m = len(X)
    c = np.zeros((nt, 2), np.int64)
    ns = int(round(np.sqrt(place.shape[1] / 12)))
    for t in nb.prange(nt):
        x = np.empty(3)
        n = np.empty(3)
        for i in range(t * m // nt, (t + 1) * m // nt):
            for q in range(len(S)):
                for j in range(3):
                    x[j] = (X[i, j] + shift[j] + L / 2) % L - L / 2 + S[q, j]
                d = np.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2)
                if d <= lo or d >= hi:
                    continue
                r = np.interp(d, D, Z)
                s = r + (1 + r) * (x[0] * V[i, 0] + x[1] * V[i, 1] + x[2] * V[i, 2]) / d / 299792.458
                if s <= a or s >= b:
                    continue
                for j in range(3):
                    n[j] = (turn[j, 0] * x[0] + turn[j, 1] * x[1] + turn[j, 2] * x[2]) / d
                f = np.arctan2(n[1], n[0])
                p = _ring(ns, n[2], (f / (0.5 * np.pi)) % 4.0)
                y = (U[i] + S[q, 3]) % 1.0
                k = np.interp(s, mid, keep)
                for h in range(2):
                    if y < place[h, p] * k:
                        if len(at):
                            o = at[t, h] + c[t, h]
                            out[0, o] = np.degrees(f) % 360.0
                            out[1, o] = np.degrees(np.arcsin(n[2]))
                            out[2, o] = s
                            out[3, o] = r
                        c[t, h] += 1
    return c


class Real:
    """one kind of a real survey's galaxies: what each place on the sky weighs, and how many galaxies there are at each redshift"""

    def __init__(s, folder, kind):
        S = [np.load(folder + '/small/%s_%s.npz' % (kind, c)) for c in ('NGC', 'SGC')]
        m = np.stack([q['place'].astype('f8') for q in S])
        s.place = m / np.median(m[m > 0])
        s.area = 4 * np.pi / m.shape[1] * s.place.sum()
        s.e = np.linspace(*SEEN[kind], 51)
        s.mid = (s.e[1:] + s.e[:-1]) / 2
        s.need = np.convolve(
            np.pad(np.histogram(np.concatenate([q['g'][2] for q in S]).astype('f8'), s.e)[0], 2, 'edge'),
            np.ones(5) / 5,
            'valid',
        )


def look(s, X, V, U, cos, a, b, p, view):
    """what the observer view of phase p sees of these galaxies between the redshifts a and b, as dense as the real survey s: for both sides of the Milky Way right ascension, declination, redshift, and the redshift without the galaxy's own motion"""
    turn, shift = frame(p, view)
    z = np.linspace(0, 1.4, 14001)
    d = distance(z, *cos)
    lo, hi = np.interp([a - 0.02, b + 0.02], z, d)
    keep = s.need / (len(U) / L**3 * np.diff(distance(s.e, *cos) ** 3) / 3 * s.area)
    S = np.array(
        [
            [(j - 1) * L for j in n] + [np.random.default_rng([p, view, *n, 7]).random()]
            for n in np.ndindex(3, 3, 3)
            if L / 2 * (np.array(n) != 1).sum() ** 0.5 < hi
        ]
    )
    go = lambda at, out: _look(X, V, U, shift, S, turn, lo, hi, z, d, a, b, s.place, s.mid, keep, at, out)
    c = go(np.zeros((0, 2), np.int64), np.zeros((4, 0), 'f4'))
    n = c.sum(0)
    at = np.cumsum(c, 0) - c
    at[:, 1] += n[0]
    out = np.empty((4, n.sum()), 'f4')
    go(at, out)
    i = (s.mid > a) & (s.mid < b)
    return out[:, : n[0]], out[:, n[0] :], (keep[i] * s.place.max()).max()


def make(name, p, folder):
    """what the four observers in phase p see, for all these recipes"""
    R = numbers_of(name)
    c = universe(R[0])
    secret = name[0] == 'u'
    f = lambda r, v, k: OUT + '/%s/%04d_%s.npz' % (r, 10 * p + v, k)
    O = outputs()
    kinds = {k for q in O.values() for k in q}
    todo = [(r, k) for r in R for k in kinds if not os.path.exists(f(r, 3, k))]
    real = {k: Real(folder, k) for k in kinds}
    part = {}
    t = time.time()
    [os.makedirs(OUT + '/' + r, exist_ok=True) for r in R]
    for z, kk in O.items():
        now = [(r, k) for r, k in todo if k in kk]
        if not now:
            continue
        H, cos = fetched(c, p, z, min(TRACERS[k, z]['least'] for k in kk), secret)
        if c and not p:
            only = os.environ.get('AT')
            os.environ['AT'] = z
            tune(name, folder)
            os.environ.pop('AT')
            os.environ.update(
                {'AT': only} if only else {}
            )  # another universe: its galaxies must first cluster like the real ones
        rank = crowding(H) if any(recipe(r, (k, z))['crowd'] for r, k in now) else None
        print('%s phase %d z = %s, %.0f s' % (name, p, z, time.time() - t), flush=True)
        for r, k in now:
            q = recipe(r, (k, z))
            X, V, U, o = populate(H, q, seed(p, k, r), rank)
            own = r[0] != 'r' or r == 'r00'
            P, S = power(X) if own else np.zeros(20), squashed(X, V, cos, np.mean(q['z']))
            np.savez(
                (os.path.dirname(sealed_()) if secret else OUT) + '/%s/ph%03d_%s_z%s.npz' % (r, p, k, z),
                cosmology=np.array(cos),
                power=P,
                squashed=S,
                halos=np.array([o['M'], o['share'], o['satellites'], o['mass'], len(U)]),
            )
            most = 0
            for v in range(4):
                A, B, m = look(real[k], X, V, U, cos, *q['z'], p, v)
                part.setdefault((r, k), {}).setdefault(v, []).append((A, B))
                most = max(most, m)
            print(
                '  %s %s z = %s: ' % (r, k, z)
                + (
                    ''
                    if secret
                    else '%d galaxies, %.3f of them satellites, threshold %.3f, mean halo %.3f, power at 0.05 h/Mpc %.0f, squashed %.0f, '
                    % (len(X), o['satellites'], o['M'], np.log10(o['mass']), P[5], S[5])
                )
                + ('enough' if most < 1 else 'TOO FEW GALAXIES')
                + ('' if secret else ', at most %.2f of them needed' % most)
                + ', %.0f s' % (time.time() - t),
                flush=True,
            )
            del X, V, U
            if len(part[r, k][0]) == sum(j == k for j, _ in TRACERS):
                for v, q in part.pop((r, k)).items():
                    x = [np.concatenate([w[h][: 3 if secret else 4] for w in q], 1) for h in (0, 1)]
                    np.savez(f(r, v, k) + '.tmp.npz', x=np.concatenate(x, 1), n=[y.shape[1] for y in x])
                    os.rename(f(r, v, k) + '.tmp.npz', f(r, v, k))


def fetch(c, phases):
    """keeps the halos of these phases (0-5) in memory for several rounds"""
    a, b = map(int, phases.split('-'))
    os.environ['KEEP'] = '1'
    for p in range(a, b + 1):
        for z, kk in outputs().items():
            if not os.path.exists(HALOS + '/c%03d_ph%03d_z%s.npz' % (c, p, z)):
                t = time.time()
                H, _ = fetched(c, p, z, min(TRACERS[k, z]['least'] for k in kk))
                print(
                    'c%03d phase %d z = %s: %d halos, %.0f s' % (c, p, z, len(H[0]), time.time() - t),
                    flush=True,
                )
                del H


def aim(kind, z, factor, old=None):
    """how strongly r00 has to cluster (in redshift space, phase 0): so many times what it does now, or what the galaxies in the file old do. The factor is the clustering of the real survey over that of the simulated ones, from fields.py"""
    f = HERE + '/recipes.json'
    T = json.load(open(f)) if os.path.exists(f) else {}
    k = 'target %s %s' % (kind, z)
    q = np.load(old)['squashed'] if old else T[k]
    T[k] = [float(v) * factor for v in (q[2] if np.ndim(q) > 1 else q)]
    json.dump(T, open(f, 'w'), indent=0, sort_keys=True)
    print(k, ' '.join('%.0f' % v for v in T[k][K]))


MADE = {
    ('SDSS', '0.100'): 'SDSS 00',
    ('BGS20', '0.200'): 'BGS20 00',
    ('BGS', '0.300'): 'BGS 00',
    ('BOSS', '0.400'): 'BOSS1 00',
    ('BOSS', '0.650'): 'BOSS2 00',
    ('LRG', '0.500'): 'LRG1 00',
    ('LRG', '0.725'): 'LRG2 00',
    ('LRG', '0.950'): 'pair 00',
    ('ELG', '0.950'): 'pair 11',
    'red with emission-line': 'pair 01',
    'both together': 'LRG+ELG 00',
}


def compare(folder, which='r00'):
    """how strongly the real galaxies cluster over those of our surveys (power, from the correlation function at 15 to 65 Mpc/h, fields.py): the factor for aim"""
    import glob
    import cosmology

    rd = lambda w: [
        dict(np.load(f)) for f in sorted(glob.glob(folder + '/fields/%s/*.npz' % w)) if '.tmp' not in f
    ]
    Q = {w: rd(w) for w in ('real', which, 'ez', 'patchy', 'abacus')}
    for key, at in MADE.items():
        n, ij = at.split()
        k = [n + '_%s_' % c + '%s' + ij for c in ('NGC', 'SGC')]
        xi = (
            lambda q: sum(q[a % 'pairs'] for a in k if a % 'pairs' in q)[cosmology.R]
            / sum(q[a % 'expected'] for a in k if a % 'pairs' in q)[cosmology.R]
        )
        get = lambda w: np.array([xi(q) for q in Q[w] if any(a % 'pairs' in q for a in k)])
        S, F = get(which), get(
            'patchy' if n.startswith('BOSS') else 'abacus' if n in ('SDSS', 'BGS20') else 'ez'
        )
        if len(S) < 2:
            continue
        x, m = xi(Q['real'][0]), S.mean(0)
        C = np.cov(F.T)
        d = np.sqrt(np.diag(C))
        C = np.linalg.inv((0.8 * C / np.outer(d, d) + 0.2 * np.eye(len(d))) * np.outer(d, d))
        fit = lambda y, t: (y @ C @ t) / (t @ C @ t)
        print(
            '%-22s real over ours %.4f ± %.4f (of which ours ± %.4f) | by distance %s | %d surveys'
            % (
                ' '.join(key) if isinstance(key, tuple) else key,
                fit(x, m),
                np.std([fit(y, F.mean(0)) for y in F], ddof=1) * (1 + 1 / len(S)) ** 0.5,
                np.std([fit(y, m) for y in S], ddof=1) / len(S) ** 0.5,
                ' '.join('%.2f' % v for v in x / m),
                len(S),
            ),
            flush=True,
        )


def tune(name, folder, p=0):
    """for each recipe the number of satellites (for the emission-line galaxies the mass of the halos) with which its galaxies cluster as strongly as they should, along with the motions: as the target in recipes.json says, or as r00 does. In another
    universe (w115): as strongly as we would see it"""
    import fcntl

    f = HERE + '/recipes.json'
    R = numbers_of(name)
    c = universe(R[0])
    secret = name[0] == 'u'
    g = sealed_().replace('truth', 'numbers') if secret else f
    for z, kinds in outputs().items():
        t0 = time.time()
        H, cos = fetched(c, p, z, min(TRACERS[k, z]['least'] for k in kinds), secret)
        rank = None
        for k in kinds:
            want = json.load(open(f)).get('target %s %s' % (k, z)) if os.path.exists(f) else None
            for r in ['r00'] * (name[0] == 'r') + [r for r in R if r != 'r00']:
                q = recipe(r, (k, z))
                free = 'M' if q['tail'] > 0 else 'more'
                zs = np.mean(q['z'])
                lo, hi = (11.2, 12.8) if free == 'M' else (np.log(1.2), np.log(150.0))
                rank = crowding(H) if q['crowd'] and rank is None else rank

                def one(y):
                    X, V, _, o = populate(
                        H, q | {free: y if free == 'M' else float(np.exp(y))}, seed(p, k), rank
                    )
                    return observed(squashed(X, V, cos, zs), cos, zs) if c else squashed(X, V, cos, zs), o

                y = q['M'] if free == 'M' else np.log(q['more'])
                P, o = one(y)
                if want is None and 'like' in q:
                    X, V, _, _ = populate(H, recipe('r00', q['like']), seed(p, k))
                    want = list(squashed(X, V, cos, zs))
                if want is None:
                    want = list(P)  # no target yet: r00 as the literature has it
                far = lambda P: float(np.log(np.mean(np.array(P)[K] / np.array(want)[K])))
                d = far(P)
                y1 = y + (0.1 if free == 'M' else -0.3) * (-1 if d > 0 else 1)
                for step in range(9):
                    if abs(d) < 0.002:
                        break
                    y1 = min(max(y1, lo), hi)
                    P1, o1 = one(y1)
                    d1 = far(P1)
                    slope = (d1 - d) / (y1 - y) if y1 != y else 0
                    if abs(d1) < abs(d):
                        (y, d, P, o), (yy, dd) = (y1, d1, P1, o1), (y, d)
                    if not slope or y in (lo, hi) and abs(d) > 0.002 and step > 3:
                        break
                    y1 = y - d / slope
                s = {free: float(y if free == 'M' else np.exp(y))}
                print(
                    '%s %s z = %s: clustering %+.4f of the target' % (r, k, z, d)
                    + (
                        ''
                        if secret
                        else ' | %s %.3f, threshold %.3f, share %.3f, satellites %.3f, mean halo %.3f | power / 1000 %s'
                        % (
                            free,
                            s[free],
                            o['M'],
                            o['share'],
                            o['satellites'],
                            np.log10(o['mass']),
                            ' '.join('%.1f' % (v / 1000) for v in np.array(P)[K]),
                        )
                    )
                    + ', %.0f s' % (time.time() - t0),
                    flush=True,
                )
                with open('/tmp/recipes.lock', 'w') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    T = json.load(open(g)) if os.path.exists(g) else {}
                    T['%s %s %s' % (r, k, z)] = s
                    if r == 'r00':
                        T['target %s %s' % (k, z)] = [float(v) for v in want]
                    json.dump(T, open(g + '.tmp', 'w'), indent=0, sort_keys=True)
                    os.rename(g + '.tmp', g)


def survey(r, i, folder, kind, variant=''):
    """one kind of a real survey's galaxies, as the observer i sees them in the universe and with the recipe r: both caps' lists (ra, dec, z, weight) and the sky. variant: with the galaxies' motions slower, faster or hotter, as in mocks.VARIANTS"""
    from mocks import seen
    from surveys import CAPS, halves

    q = np.load(OUT + '/%s/%04d_%s.npz' % (r, i, kind))
    g = q['x'].astype('f8')
    n = int(q['n'][0])
    if variant and variant != '-weak':
        g[2] = seen(variant, g[2], g[3], kind, i)
    return (
        [[x[0], x[1], x[2], np.ones(x.shape[1])] for x in (g[:, :n], g[:, n:])],
        [np.load(folder + '/small/%s_%s.npz' % (kind, c))['place'].astype('f8') for c in CAPS],
        halves(),
    )


def quiet(kind, what, where):
    """an error in a hidden universe: where it happened, but not its text, which could name the universe"""
    import traceback

    print(
        'failed with',
        kind.__name__,
        'at',
        ' '.join('%s:%d' % (os.path.basename(q.filename), q.lineno) for q in traceback.extract_tb(where)),
        file=sys.stderr,
    )


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2][0] == 'u':
        sys.excepthook = quiet
    if sys.argv[1] == 'aim':
        aim(sys.argv[2], sys.argv[3], float(sys.argv[4]), *sys.argv[5:])
    if sys.argv[1] == 'tune':
        tune(sys.argv[2], sys.argv[3])
    if sys.argv[1] == 'make':
        make(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    if sys.argv[1] == 'fetch':
        fetch(int(sys.argv[2][1:]), sys.argv[3])
    if sys.argv[1] == 'compare':
        compare(sys.argv[2])
