"""How does the grid watershed depend on its smoothing length? smoothing.py <universe> <sample g|b>
Smoothing is in units of the mean galaxy spacing. Same columns as cat.py, saved to cat/<U>_<g>s.npz"""

import sys
import os
import time
import numpy as np
import lib
from lists import at, U, O, RS, L, Ls


def main(u, g):
    fn = f'{O}{u}_{g}s.npz'
    if os.path.exists(fn):
        return
    t0 = time.time()
    out = {}
    d4 = np.load(U + u + '_d4.npy').astype('f8')
    T = {r: lib.smooth(d4, Ls, r, 'tophat') for r in (15.0, 20.0)}
    q = np.random.default_rng(3).random((200000, 3)) * L
    out['q20'] = np.quantile(at(T[20.0], q), [0.05, 0.1, 0.2])
    out['mat'] = T[15.0].mean(2).astype('f4')
    for a in (1, 2):
        for sp, F in (('r', 0.0), ('z', 1.0)):
            x, _ = lib.galaxies(f'{U}{u}_{g}{a}.f32', 2, F)
            n = int(L / 4)
            G = [lib.smooth(lib.contrast(x, Ls, (n,) * 3), Ls, r, 'tophat') for r in RS]
            for s in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.3, 1.6):
                v, _ = lib.gridws(x, Ls, sig=s, cell=0.5 * min(s, 1), full=True)
                c = v['par']
                out[f's{s}|{sp}{a}'] = np.c_[
                    c, v['Rc'], v['dmin'], np.stack([at(f, c) for f in G], 1), at(T[15.0], c), at(T[20.0], c)
                ].astype('f4')
    np.savez_compressed(fn, **out)
    print(u, g, 'scales', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
