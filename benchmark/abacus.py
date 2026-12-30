"""Independent check on a professional simulation: AbacusHOD LRG-like mock shipped with VERSUS. Split galaxies in two random halves -> how many voids are found again? Same thing on my own box."""

from root import *
from met import *
import fnd
import time

Lb = 1000.0
d = 15.0
M = 50.0
a = np.load(ROOT + '/finders/VERSUS/data/gal_pos_AbacusHOD_c000_ph000.npy', mmap_mode='r')
a = np.asarray(a)


def cube(i):
    o = np.array([[-1000, -1000, -1000], [0, 0, -1000]][i], float)
    m = ((a >= o) & (a < o + Lb)).all(1)
    return a[m] - o


S = {'Abacus A': cube(0), 'Abacus B': cube(1)}
for p in ('S1', 'S2'):
    x = gal(p, 'g1')[:, :3] % L
    S['mine ' + p] = x[(x < Lb).all(1)]
rng = np.random.default_rng(5)
for f in sys.argv[1:]:
    for s, x in S.items():
        t = time.time()
        h = rng.random(len(x)) < 0.5
        C = []
        for y in (x[h], x[~h]):
            v = fnd.vide(y, Lb, full=True, tag='ab') if f == 'vide' else getattr(fnd, f)(y, Lb)
            C.append(v)
        for nm, c0 in ((f, 0),) + ((('videC', 6),) if f == 'vide' else ()):
            u = []
            for v in C:
                c = np.c_[v[:, c0 : c0 + 3], v[:, 3]]
                k = ((c[:, :3] > M) & (c[:, :3] < Lb - M)).all(1)
                c = c[k]
                u.append(c[np.argsort(-c[:, 3])])
            K = min(500, len(u[0]) // 2)
            q = T(u[1][: 2 * K, :3]).query(u[0][:K, :3])[0]
            m = (q < d).mean()
            ch = 1 - np.exp(-2 * K * 4 / 3 * np.pi * d**3 / (Lb - 2 * M) ** 3)
            print(
                f'{s:9s} {nm:7s} gal {h.sum()} voids {len(u[0])} top{K} R>{u[0][K-1,3]:.0f} found again {m:.2f} chance {ch:.2f} corrected {(m-ch)/(1-ch):.2f} | {time.time()-t:.0f}s',
                flush=True,
            )
