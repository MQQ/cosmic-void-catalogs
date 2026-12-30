"""Run the public finders on the simulated galaxies and save each void list in res/. Lists already there are skipped.
usage: runner.py [finder ...]    names: exodus versus swater voxel vide dived bitvf avism avismv voidfinder
cases: S1g1r = box S1, galaxy sample g1, real space. Last part: r real space, z redshift space, a0/a1/a2 stretched by 5%
along x/y/z (Alcock-Paczynski test), s axes swapped. P1, P2 = random points."""

import sys
import time
import os
import json
import resource
from fnd import *

L = 1024.0
S = 1.05


def stretch(x, ax):
    y = np.roll(x, 2 - ax, axis=1).copy()
    y = y[y[:, 2] < L / S]
    y[:, 2] *= S
    return y  # LOS always z


def case(c):
    if c[0] == 'P':
        return np.random.default_rng(int(c[1])).random((536154, 3)) * L
    p, g, m = c[:2], c[2:4], c[4:]
    if m == 'r':
        return gal(p, g)
    if m == 'z':
        return gal(p, g, True)
    if m[0] == 'a':
        return stretch(gal(p, g), int(m[1]))
    if m == 's':
        return np.roll(gal(p, g), 1, axis=1)


def vel(c):
    q = np.fromfile(f'{c[:2]}_{c[2:4]}.f32', 'f4').reshape(-1, 6).astype('f8')
    return q[:, 3:]


rep = ['S1g1r', 'S1g2r', 'S1g3r', 'S1g4r', 'S2g1r', 'S2g2r']
z = ['S1g1z', 'S1g2z', 'S2g1z']
ap = ['S1g1a2', 'S1g1a0', 'S1g1a1', 'S2g1a2', 'S2g1a0', 'S2g1a1']
o = ['P1', 'P2', 'S1g1s']
allc = rep + z + ap + o
few = ['S1g1r', 'S1g2r', 'S2g1r', 'S1g1z', 'P1', 'S1g1a2', 'S2g1a2']
jobs = [
    ('exodus', allc),
    ('versus', allc),
    ('swater', allc),
    ('voxel', allc),
    ('vide', allc),
    ('dived', rep + z + ['P1'] + ap[:4]),
    ('bitvf', few),
    ('avism', ['S1g1r', 'S1g2r', 'P1', 'S1g1s']),
    ('avismv', ['S1g1r', 'S1g2r', 'S1g1s']),
    ('voidfinder', ['S1g1r', 'S1g2r', 'S1g1z']),
]
only = sys.argv[1:]
for f, cs in jobs:
    if only and f not in only:
        continue
    for c in cs:
        fn = f'res/{f}__{c}.npy'
        if os.path.exists(fn):
            continue
        t = time.time()
        try:
            x = case(c)
            if f == 'vide':
                a = vide(x, L, full=True)
            elif f == 'avismv':
                v = vel(c)
                a = avism(
                    np.roll(x, -1, 1) if False else x, L, v=np.roll(v, 1, axis=1) if c[-1] == 's' else v
                )
            else:
                a = globals()[f](x, L)
            np.save(fn, a)
            print(f, c, len(a), '%.1fs' % (time.time() - t), flush=True)
        except Exception as e:
            print(f, c, 'ERR', repr(e)[-300:], flush=True)
print('ALLDONE')
