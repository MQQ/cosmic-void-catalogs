"""Edges: cut a 624 Mpc/h cube out of the periodic box, give the finder randoms, compare with the full-box voids."""

from root import *
import time
from met import *
import fnd
import logging
import contextlib
import io

a0, a1 = 200.0, 824.0
x = gal('S1', 'g1')[:, :3] % L
m = ((x > a0) & (x < a1)).all(1)
d = x[m]
rng = np.random.default_rng(5)
r = rng.uniform(a0, a1, (20 * len(d), 3))
print(len(d), 'galaxies in', (a1 - a0) ** 3 / 1e9, 'Gpc3')
which = sys.argv[1]
t = time.time()
if which == 'versus':
    from VERSUS import SphericalVoids

    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        v = SphericalVoids(
            data_positions=d.copy(), random_positions=r.copy(), data_cols=['X', 'Y', 'Z'], cellsize=4.0
        )
        v.run_voidfinding(None, void_delta=-0.8, void_overlap=True, void_merge=0.9, threads=2)
    a = np.c_[np.asarray(v.position), v.radius]
    full = ld('versus', 'S1g1r')[:, :4]
    print('volume seen', float(v.volume) / 1e9)
elif which == 'bitvf':
    import bitvf
    import inspect

    print([q for q in dir(bitvf) if not q.startswith('_')])
    print(inspect.signature(bitvf.run_survey) if hasattr(bitvf, 'run_survey') else '')
    sys.exit()
print(
    'time %.0fs' % (time.time() - t),
    'voids',
    len(a),
    'pos range',
    a[:, :3].min(0),
    a[:, :3].max(0),
    'R',
    a[:, 3].min(),
    a[:, 3].max(),
)
np.save(f'w/edge_{which}.npy', a)
ins = ((full[:, :3] > a0) & (full[:, :3] < a1)).all(1)
F = full[ins]
dist = np.minimum(F[:, :3] - a0, a1 - F[:, :3]).min(1)
t = T(a[:, :3])
q, i = t.query(F[:, :3])
da = np.minimum(a[:, :3] - a0, a1 - a[:, :3]).min(1)
print('full-box voids inside', len(F))
for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 100), (100, 320)):
    s = (dist >= lo) & (dist < hi)
    s2 = (da >= lo) & (da < hi)
    ok = q < 8
    vol = ((624 - 2 * lo) ** 3 - (max(624 - 2 * hi, 0)) ** 3) / 1e6
    print(
        f'dist {lo:3d}-{hi:3d}: full {s.sum():4d} recovered {ok[s].mean():.2f} radius ratio {np.median(a[i[s&ok],3]/F[s&ok,3]) if (s&ok).any() else np.nan:.2f} | found there {s2.sum():4d} expected {s.sum()}'
    )
