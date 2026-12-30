"""AP and growth information in the void-galaxy correlation, finder by finder.
ap_runs.py <universe> <line of sight 0-2>: finds voids again for every change of cosmology and stores pair sums by sub-box.
"""

import sys
import os
import time
import numpy as np
import lib
from paths import *

U, O = UNI, AP
E, D = 0.05, 0.25  # stretch and velocity steps
RANK = np.array([0, 500, 1000, 2000, 4000, 10**9])
NR = 5
SM, NB = 120.0, 15
S = lambda e: np.array([(1 + e) ** (-1 / 3)] * 2 + [(1 + e) ** (2 / 3)])


def tile(x, Ls, side=1232.0):
    """fill a cube with periodic copies, for codes that only take cubes; the original box sits in the middle"""
    o = (side - Ls) / 2
    out = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                y = x + np.array([a, b, c]) * Ls + o
                m = np.all((y >= 0) & (y < side), 1)
                if m.any():
                    out.append(y[m])
    return np.concatenate(out), o


def exodus(x, Ls, delta=-0.8, cell=4.0):
    import pysif

    if not getattr(pysif, '_up', 0):
        pysif.system_init()
        pysif._up = 1
        pysif.set_setting('fft_tuning_max_gib', '0')
    cube = np.ptp(Ls) < 1e-9
    y, o, L = (x, 0.0, float(Ls[0])) if cube else (*tile(x, Ls), 1232.0)
    y = np.asarray(y, pysif.real)
    y[y >= L] = 0
    f = pysif.field_from_numpy(y[:, 0].copy(), y[:, 1].copy(), y[:, 2].copy())
    g = pysif.Grid(n_cells=int(L / cell), box_length=L)
    g.assign(f, scheme='cic')
    g.to_density_contrast()
    # the threshold is relative to the mean of the tiled cube; the difference from the true mean is below 1 per cent
    r = np.exp(np.arange(np.log(15.0), np.log(66.0), 0.05)).astype(pysif.real)
    m = pysif.ChainMesh(
        n_cells=pysif.finders.suggest_mesh_cells(n_particles=len(y), box_length=L, max_radius=float(r.max())),
        box_length=L,
        field=f,
    )
    c = pysif.finders.exodus_raw(grid=g, mesh=m, radii=r, threshold=delta, checkpoint=False)
    p = np.c_[np.asarray(c.cx), np.asarray(c.cy), np.asarray(c.cz)].astype(float) - o
    R = np.asarray(c.radii, float)
    k = np.all((p >= 0) & (p < Ls), 1)
    return p[k], R[k]


def lists(x, Ls, slow=True, rng=None):
    """name -> (centres, size used for ranking). Ranking by size, largest first, as each finder's users do"""
    o = {}
    g, d = lib.gridws(x, Ls, node=True)
    o['grid'] = (g['vox'], g['R'])
    o['gridB'] = (g['bary'], g['R'])
    g, _ = lib.gridws(x, Ls, cell=0.5, full=True)
    o['own'] = (g['par'], g['Rc'])
    for s in (0.6, 1.5):
        g, _ = lib.gridws(x, Ls, sig=s, cell=0.5 * min(s, 1), full=True)
        o[f'own{s}'] = (g['par'], g['Rc'])
    c, R = exodus(x, Ls)
    o['exodus'] = (c, R)
    if slow:
        v = lib.vide(x, Ls)
        o['vide'] = (v['macro'], v['R'])
        o['videC'] = (v['circ'], v['R'])
    # density split: random points sorted by the smoothed galaxy density. Rank bins become fifths
    q = np.random.default_rng(7).random((60000, 3)) * Ls
    n = d.shape
    h = Ls / np.array(n)
    from scipy.ndimage import map_coordinates

    e = map_coordinates(d, (q / h).T, order=1, mode='grid-wrap')
    o['split'] = (q, -e)
    return o


def ranks(name, R):
    o = np.empty(len(R), int)
    o[np.argsort(-R, kind='stable')] = np.arange(len(R))
    return o * 5 // len(R) if name == 'split' else np.searchsorted(RANK, o, 'right') - 1


def main(u, ax, slow=True):
    fn = f'{O}{u}_{ax}.npz'
    if os.path.exists(fn):
        return
    os.makedirs(O, exist_ok=True)
    t0 = time.time()
    out = {}
    f = f'{U}{u}_g1.f32'
    gal = lambda F, e: lib.galaxies(f, ax, F, e)

    def store(key, c, rk, T):
        lab = rk * 64 + lib.subbox(c, T.Ls)
        out[key + '|p'] = T.count(c, lab, NR * 64, SM, NB).reshape(NR, 64, NB, 2).astype('f4')
        out[key + '|n'] = np.bincount(lab, minlength=NR * 64).reshape(NR, 64)

    T = {}
    for nm, F, e in (
        ('base', 1.0, 0.0),
        ('e+', 1.0, E),
        ('e-', 1.0, -E),
        ('f+', 1 + D, 0.0),
        ('f-', 1 - D, 0.0),
    ):
        x, Ls = gal(F, e)
        T[nm] = lib.Tracer(x, Ls)
    # galaxies with galaxies
    for nm, t in T.items():
        c = t.x[np.random.default_rng(5).random(len(t.x)) < 0.5]
        store(f'gal|z|{nm}', c, np.zeros(len(c), int), t)  # half the galaxies as centres is enough
    # voids found in redshift space
    base = None
    for nm, t in T.items():
        L_ = lists(t.x, t.Ls, slow)
        for k, (c, R) in L_.items():
            store(f'{k}|z|{nm}', c, ranks(k, R), t)
        if nm == 'base':
            base = L_
    for k, (c, R) in base.items():  # the textbook case: the same voids, moved like galaxies
        for nm, e in (('e+', E), ('e-', -E)):
            store(f'{k}|i|{nm}', c * S(e), ranks(k, R), T[nm])
    # voids found in real space (perfect reconstruction), galaxies in redshift space
    for nm, e in (('base', 0.0), ('e+', E), ('e-', -E)):
        x, Ls = gal(0.0, e)
        for k, (c, R) in lists(x, Ls, slow).items():
            store(f'{k}|r|{nm}', c, ranks(k, R), T[nm])
            if nm == 'base':
                for m in ('f+', 'f-'):
                    store(f'{k}|r|{m}', c, ranks(k, R), T[m])
    np.savez_compressed(fn, **out)
    print(u, ax, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), len(sys.argv) < 4)
