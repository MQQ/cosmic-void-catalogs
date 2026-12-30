"""Void lists of every finder in one universe, with what is needed to judge them.
lists.py <universe> <sample letter g|b> [fast]: two galaxy samples of the same matter, in real space (r) and redshift space (z, line of sight on the z axis)
"""

import sys
import os
import time
import numpy as np
import lib
from paths import *
from ap_runs import exodus
from scipy.ndimage import map_coordinates, minimum_filter

U, O = UNI, LISTS
RS = (15.0, 20.0, 30.0, 45.0)
L = 1024.0
Ls = np.array([L] * 3)


def at(f, c, node=False):
    n = np.array(f.shape)
    return map_coordinates(f, (np.mod(c, L) / (L / n) - (0 if node else 0.5)).T, order=1, mode='grid-wrap')


def slices(x, ns=12, sm=10.0, n=256):
    """2D voids (Sanchez+ 2017 style): minima of the smoothed projected galaxy map in slices along the line of sight"""
    k = np.fft.fftfreq(n, L / n) * 2 * np.pi
    kz = np.fft.rfftfreq(n, L / n) * 2 * np.pi
    W = np.exp(-0.5 * (k[:, None] ** 2 + kz**2) * sm**2)
    out = []
    for s in range(ns):
        m = (x[:, 2] >= s * L / ns) & (x[:, 2] < (s + 1) * L / ns)
        h = np.histogram2d(x[m, 0], x[m, 1], n, [[0, L], [0, L]])[0]
        d = np.fft.irfft2(np.fft.rfft2(h / h.mean() - 1) * W, s=(n, n))
        i, j = np.where((d == minimum_filter(d, 3, mode='wrap')) & (d < 0))
        out.append(np.c_[(i + 0.5) * L / n, (j + 0.5) * L / n, np.full(len(i), (s + 0.5) * L / ns), -d[i, j]])
    return np.concatenate(out)


def main(u, g, slow=True):
    fn = f'{O}{u}_{g}.npz'
    if os.path.exists(fn):
        return
    os.makedirs(O, exist_ok=True)
    t0 = time.time()
    out = {}
    d4 = np.load(U + u + '_d4.npy').astype('f8')
    T = {r: lib.smooth(d4, Ls, r, 'tophat') for r in (15.0, 20.0)}
    q = np.random.default_rng(3).random((200000, 3)) * L
    out['q20'] = np.quantile(at(T[20.0], q), [0.05, 0.1, 0.2])
    for a in (1, 2):
        for sp, F in (('r', 0.0), ('z', 1.0)):
            x, _ = lib.galaxies(f'{U}{u}_{g}{a}.f32', 2, F)
            mps = (L**3 / len(x)) ** (1 / 3)
            o = {}
            v, dd = lib.gridws(x, Ls, node=True)
            o['grid'] = (v['vox'], v['R'], v['dmin'])
            o['gridB'] = (v['bary'], v['R'], v['dmin'])
            v, _ = lib.gridws(x, Ls, cell=0.5, full=True)
            o['own'] = (v['par'], v['Rc'], v['dmin'])
            v, _ = lib.gridws(x, Ls, cell=0.310175, full=True)
            o['ownf'] = (v['par'], v['Rc'], v['dmin'])
            for s in (0.6, 0.8, 1.3):
                v, _ = lib.gridws(x, Ls, sig=s, cell=0.5 * min(s, 1), full=True)
                o[f'own{s}'] = (v['par'], v['Rc'], v['dmin'])
            c, R = exodus(x, Ls)
            o['exodus'] = (c, R, -R)
            if slow:
                v = lib.vide(x, Ls)
                o['vide'] = (v['macro'], v['R'], v['dcore'] - 1)
                o['videC'] = (v['circ'], v['R'], v['dcore'] - 1)
            p = slices(x)
            o['slice'] = (p[:, :3], p[:, 3], -p[:, 3])
            n = int(L / 4)
            G = [lib.smooth(lib.contrast(x, Ls, (n,) * 3), Ls, r, 'tophat') for r in RS]
            for k, (c, R, dm) in o.items():
                out[f'{k}|{sp}{a}'] = np.c_[
                    c, R, dm, np.stack([at(f, c) for f in G], 1), at(T[15.0], c), at(T[20.0], c)
                ].astype('f4')
            out[f'galmap|{sp}{a}'] = (
                lib.smooth(lib.contrast(x, Ls, (n,) * 3), Ls, 15.0, 'tophat').mean(2).astype('f4')
            )  # the projected galaxy map itself
            e = map_coordinates(dd, (q[:60000] / (L / dd.shape[0])).T, order=1, mode='grid-wrap')
            out[f'split|{sp}{a}'] = np.c_[q[:60000], -e].astype('f4')
    out['mat'] = T[15.0].mean(2).astype('f4')
    np.savez_compressed(fn, **out)
    print(u, g, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], len(sys.argv) < 4)
