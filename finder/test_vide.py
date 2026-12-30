"""Which holes and gaps may VIDE's map show?

    test_vide.py holes BOSS2 101       round holes of one size, 8% of the area, in a simulated BOSS: shown to VIDE, or hidden from it
    test_vide.py gaps LRG2 101         a simulated survey cut to DR1's real outline (data/skies.npz): holes and gaps narrower than so many galaxy spacings hidden from VIDE

Truly empty: the matter within 20 Mpc/h is among the emptiest tenth of all places. Needs data/round3."""

import sys
import os
import warnings
import numpy as np
import healpy as hp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT + '/benchmark/round3')
warnings.simplefilter('ignore')
import catalog
from outline import Outline
from where import *
import mocks as sim
import patchy
from sparse import at, matter
from types import SimpleNamespace
from scipy.spatial import cKDTree

mode, name, u = sys.argv[1:4]
T, q10 = matter(UNI + 'E' + u + ('z95' if name in ('LRG3', 'LRG+ELG') else 'z50'))


def run(tag, g, r, O, shown, s, r0, r1):
    p = SimpleNamespace(
        name=name,
        cap='NGC',
        g=g,
        r=r,
        wg=np.ones(len(g)),
        wr=np.full(len(r), len(g) / len(r)),
        outline=shown,
        d0=r0,
        d1=r1,
        z0=0,
        z1=0,
        n=len(g),
        area=0,
    )
    v = catalog.vide(p, ROOT + '/data/work_vide_%s_%s' % (name, u), s, hide=0)
    e = at(T, v['x']) < q10
    k = v['vide_edge'] == 0
    far = O.cover(v['x'], 2 * s) >= 0.9
    big = v['r_vide'] > np.median(v['r_vide'][k])
    print(
        '%s | %5d voids | clean by VIDE %5d (%.0f%%), truly empty %.3f, their larger half %.3f, flagged %.3f | clean and clear by our rule %5d, truly empty %.3f'
        % (
            tag,
            len(e),
            k.sum(),
            100 * k.mean(),
            e[k].mean(),
            e[k & big].mean(),
            e[~k].mean(),
            (k & far).sum(),
            e[k & far].mean(),
        ),
        flush=True,
    )


if mode == 'holes':
    kind, z0, z1, _ = sim.SAMPLES[name]
    r0, r1 = float(sim.dist(z0)), float(sim.dist(z1))
    N2 = 1024
    big = hp.ud_grade(sim.rate(kind, 'NGC')[1].astype(float), N2) > 0.5
    C2 = np.array(hp.pix2vec(N2, np.arange(hp.nside2npix(N2)))).T
    low = lambda q: hp.ud_grade(q.astype(float), 256) > 0.3
    unit = lambda x: x / np.sqrt((x**2).sum(1))[:, None]
    g, r = sim.make(kind, 'NGC', z0, z1, [UNI + 'E%sz50_g11.f32' % u])
    full = Outline(low(big), r0, r1)
    s = (full.volume() / len(g)) ** (1 / 3)
    run('no holes                  ', g, r, full, full, s, r0, r1)
    for deg in (0.25, 0.5, 1.0):
        rng = np.random.default_rng(int(u))
        a = np.radians(deg / 2)
        k = rng.choice(
            np.flatnonzero(big), int(0.0834 * big.mean() * 4 * np.pi / (2 * np.pi * (1 - np.cos(a))))
        )
        t = cKDTree(C2[k])
        out = lambda x: np.isinf(t.query(unit(x), distance_upper_bound=2 * np.sin(a / 2), workers=4)[0])
        H = Outline(low(big & out(C2)), r0, r1)
        x, y = g[out(g)], r[out(r)]
        run('holes of %.2f deg, shown  ' % deg, x, y, H, H, s, r0, r1)
        run('holes of %.2f deg, hidden ' % deg, x, y, H, full, s, r0, r1)
if mode == 'gaps':
    sky = np.load(ROOT + '/data/skies.npz')[{'LRG2': 'LRG1'}.get(name, name) + '_NGC']
    (g0, x0, g1, x1), F, n, r0, r1 = patchy.skies(name, 'NGC', 'E' + u)
    O = Outline(sky, r0, r1)
    g, r = g1[O.inside(g1)], x1[O.inside(x1)]
    s = (O.volume() / len(g)) ** (1 / 3)
    mid = ((r0**3 + r1**3) / 2) ** (1 / 3)
    for w in (0, 1.0, 1.5, 2.5, 4.0):
        C = O if w == 0 else O.close(0.5 * w * s / mid)
        run(
            'hidden below %.1f spacings (%.2f deg), area +%4.1f%%'
            % (w, np.degrees(w * s / mid), 100 * (C.sky.sum() / O.sky.sum() - 1)),
            g,
            r,
            O,
            C,
            s,
            r0,
            r1,
        )
