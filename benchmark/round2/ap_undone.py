"""The test of ap_runs.py with voids found after a realistic reconstruction. ap_undone.py <universe> <line of sight 0-2>
The redshift distortions are undone with linear theory from the galaxies themselves, always with the growth rate and bias of the assumed cosmology.
Mode p: voids found after that, galaxies left in redshift space (arXiv:1805.09349). Mode q: voids and galaxies both after it (arXiv:2509.08884).
The run called sat has the unchanged cosmology, with the random motions of satellites added (spaces.py)."""

import sys
import os
import time
import numpy as np
import lib
from paths import *
from ap_runs import lists, ranks, E, D, NR, SM, NB
from spaces import undo, satellites


def main(u, ax):
    fn = f'{UNDO}{u}_{ax}.npz'
    if os.path.exists(fn):
        return
    os.makedirs(UNDO, exist_ok=True)
    t0 = time.time()
    out = {}
    f = f'{UNI}{u}_g1.f32'
    for nm, F, e in (
        ('base', 1.0, 0.0),
        ('e+', 1.0, E),
        ('e-', 1.0, -E),
        ('f+', 1 + D, 0.0),
        ('f-', 1 - D, 0.0),
        ('sat', 1.0, 0.0),
    ):
        x, Ls = lib.galaxies(f, ax, F, e)
        if nm == 'sat':
            x = satellites(u, ax, lib.galaxies(f, ax, 0.0)[0], x)[0]
        y = x.copy()
        y[:, 2] = (y[:, 2] - undo(x, Ls)) % Ls[2]
        T = {'p': lib.Tracer(x, Ls), 'q': lib.Tracer(y, Ls)}
        c = np.random.default_rng(5).random(len(y)) < 0.5
        g = T['q'].x[c]
        lab = lib.subbox(g, Ls)
        out[f'gal|q|{nm}|p'] = T['q'].count(g, lab, 64, SM, NB).reshape(1, 64, NB, 2).astype('f4')
        out[f'gal|q|{nm}|n'] = np.bincount(lab, minlength=64).reshape(1, 64)
        for k, (c, R) in lists(y, Ls).items():
            lab = ranks(k, R) * 64 + lib.subbox(c, Ls)
            for m, t in T.items():
                out[f'{k}|{m}|{nm}|p'] = t.count(c, lab, NR * 64, SM, NB).reshape(NR, 64, NB, 2).astype('f4')
                out[f'{k}|{m}|{nm}|n'] = np.bincount(lab, minlength=NR * 64).reshape(NR, 64)
    np.savez_compressed(fn, **out)
    print(u, ax, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
