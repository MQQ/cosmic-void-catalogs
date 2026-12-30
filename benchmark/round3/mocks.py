"""Mock surveys with the footprint and the galaxy density of DESI DR1 or BOSS, cut from our own universes. The observer sits at the origin and the cubes repeat, so nothing here has an
evolving bias or real groups. sample(name, cap) gives galaxies, random points, the footprint and the two distance limits.
"""

import numpy as np
import healpy as hp
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from where import *
import lib  # benchmark/round2

NS, L, OM = 256, 1024.0, 0.3152
M = np.load(WORK + 'maps.npz')
_z = np.linspace(0, 3, 6001)
_r = np.r_[0, cumulative_trapezoid(2997.92458 / np.sqrt(OM * (1 + _z) ** 3 + 1 - OM), _z)]
dist, red = interp1d(_z, _r), interp1d(_r, _z)
# DESI: share of the targets with a redshift after 0, 1, 2 ... passes (arXiv:2411.12020, table 5), and the share of the sky that its small masks leave
DONE = {
    'LRG': [0, 0.513, 0.706, 0.855, 0.923, 0.966, 0.98, 0.99],
    'ELG': [0, 0.167, 0.305, 0.486, 0.645, 0.77, 0.86, 0.92],
    'QSO': [0, 0.773, 0.96, 0.985, 0.99, 0.995, 0.997, 0.998],
    'BGS': [0, 0.488, 0.761, 0.893, 0.957, 0.96, 0.96, 0.96],
}
LEFT = {'LRG': 0.612, 'ELG': 0.632, 'QSO': 0.773, 'BGS': 0.78}
FILE = {'LRG': 'LRG', 'ELG': 'ELG_LOPnotqso', 'QSO': 'QSO', 'BGS': 'BGS_BRIGHT-21.5'}
BOSS = interp1d(
    [0, 0.15, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 5],
    np.array([3, 3, 3, 3, 2.9, 3.2, 3.6, 3.1, 2.2, 1.2, 0.55, 0.2, 0]) * 1e-4,
)  # approximate: 11% to 13% more galaxies than BOSS has
G = UNI + 'E102'
SAMPLES = {
    'BGS': ('BGS', 0.1, 0.4, [('BGS', [G + 'z50_g11.f32', G + 'z50_g12.f32'])]),
    'LRG1': ('LRG', 0.4, 0.6, [('LRG', [G + 'z50_g11.f32'])]),
    'LRG2': ('LRG', 0.6, 0.8, [('LRG', [G + 'z50_g11.f32'])]),
    'LRG3': ('LRG', 0.8, 1.1, [('LRG', [G + 'z95_g91.f32'])]),
    'LRG+ELG': ('LRG+ELG', 0.8, 1.1, [('LRG', [G + 'z95_g91.f32']), ('ELG', [G + 'z95_g95.f32'])]),
    'BOSS1': ('BOSS', 0.2, 0.5, [('BOSS', [G + 'z50_g11.f32'])]),
    'BOSS2': ('BOSS', 0.5, 0.75, [('BOSS', [G + 'z50_g11.f32'])]),
}


def rate(kind, cap):
    """the expected galaxies per (Mpc/h)^3 as a function of pixel and redshift, and the footprint"""
    if kind == 'BOSS':
        m = M['north' if cap == 'NGC' else 'south']
        return (lambda q, z: m[q] * BOSS(z)), m
    p = M['bright' if kind == 'BGS' else 'dark'].astype(int) * (M['NGC'] if cap == 'NGC' else ~M['NGC'])
    if kind == 'LRG+ELG':
        a, b = rate('LRG', cap)[0], rate('ELG', cap)[0]
        return (lambda q, z: a(q, z) + b(q, z)), p > 0
    t = np.loadtxt(DESI + '%s_%s_nz.txt' % (FILE[kind], cap))
    f = interp1d(np.r_[0, t[:, 0], 5], np.r_[t[0, 3], t[:, 3], 0], bounds_error=False, fill_value=0)
    c = np.array(DONE[kind])[np.minimum(p, 7)] * LEFT[kind]
    return (lambda q, z: c[q] * f(z)), p > 0


def sky(x):
    return hp.vec2pix(NS, x[:, 0], x[:, 1], x[:, 2]), np.sqrt((x**2).sum(1))


def make(kind, cap, z0, z1, files, nr=20, seed=1):
    """galaxies and nr times as many random points. The files are draws of 3.6e-4 galaxies per (Mpc/h)^3 each"""
    dens = 3.6e-4 * len(files)
    f, m = rate(kind, cap)
    r0, r1 = float(dist(z0)), float(dist(z1))
    rng = np.random.default_rng(seed)
    v = np.array(hp.pix2vec(NS, np.where(m)[0])).T
    X = np.concatenate([lib.galaxies(q, 2, 1.0)[0] for q in files])
    lo, hi = np.minimum(v.min(0) * r1, v.min(0) * r0) - 5, np.maximum(v.max(0) * r1, v.max(0) * r0) + 5
    gal, ran, top = [], [], 0

    def cut(x):
        q, r = sky(x)
        k = (r > r0) & (r < r1)
        x, q, r = x[k], q[k], r[k]
        p = f(q, red(r)) / dens
        return x[rng.random(len(x)) < p], p.max() if len(p) else 0

    for o in (
        np.stack(
            np.meshgrid(
                *[np.arange(np.floor(a / L), np.floor(b / L) + 1) for a, b in zip(lo, hi)], indexing='ij'
            ),
            -1,
        ).reshape(-1, 3)
        * L
    ):
        if np.sqrt((np.maximum(np.maximum(o, -(o + L)), 0) ** 2).sum()) > r1:
            continue
        g, t = cut(X + o)
        gal.append(g)
        top = max(top, t)
        for _ in range(nr // 10):
            ran.append(cut(rng.random((int(dens * 10 * L**3), 3)) * L + o)[0])
    assert top < 1.25, 'the universe has too few galaxies for this sample'
    return np.concatenate(gal), np.concatenate(ran)


def sample(name, cap, nr=20):
    kind, z0, z1, parts = SAMPLES[name]
    a = [make(k, cap, z0, z1, f, nr, i + 3) for i, (k, f) in enumerate(parts)]
    return (
        np.concatenate([q[0] for q in a]),
        np.concatenate([q[1] for q in a]),
        rate(kind, cap)[1],
        float(dist(z0)),
        float(dist(z1)),
    )


_g = np.random.default_rng(1)
_u = _g.normal(size=(500, 3))
BALL = _u / np.sqrt((_u**2).sum(1))[:, None] * _g.random((500, 1)) ** (1 / 3)


def cover(c, R, mask, r0, r1):
    """the share of a sphere of radius R around each point that lies inside the survey"""
    n = np.zeros(len(c))
    for b in BALL:
        q, s = sky(c + b * R)
        n += mask[q] & (s > r0) & (s < r1)
    return n / len(BALL)
