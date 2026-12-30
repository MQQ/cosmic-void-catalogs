"""Our finder and the pair counts on one large sample: time, memory, and whether the voids stay when only the grid moves. cost.py <sample> [cap]. Saves the mock for cost_vide.py."""

import sys
import time
import resource
import numpy as np
import numba as nb
from where import *
import mocks
import fastvoid as fv
from scipy.spatial import cKDTree

name, cap = sys.argv[1], (sys.argv[2:] + ['NGC'])[0]
gb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


@nb.njit(parallel=True)
def pairs(c, x, st, lo, cs, m0, m1, m2, R, nr, nm):
    """void-galaxy pairs by distance and by the angle to the line of sight"""
    H = np.zeros((nb.get_num_threads(), nr, nm))
    s = int(np.ceil(R / cs))
    for v in nb.prange(len(c)):
        th = nb.get_thread_id()
        u = c[v] / np.sqrt((c[v] ** 2).sum())
        a0 = int((c[v, 0] - lo[0]) / cs)
        b0 = int((c[v, 1] - lo[1]) / cs)
        c0 = int((c[v, 2] - lo[2]) / cs)
        for a in range(max(a0 - s, 0), min(a0 + s + 1, m0)):
            for b in range(max(b0 - s, 0), min(b0 + s + 1, m1)):
                q0 = (a * m1 + b) * m2
                for q in range(st[q0 + max(c0 - s, 0)], st[q0 + min(c0 + s + 1, m2)]):
                    dx = x[q, 0] - c[v, 0]
                    dy = x[q, 1] - c[v, 1]
                    dz = x[q, 2] - c[v, 2]
                    d = np.sqrt(dx * dx + dy * dy + dz * dz)
                    if 0 < d < R:
                        H[
                            th,
                            int(d / R * nr),
                            min(int(abs(dx * u[0] + dy * u[1] + dz * u[2]) / d * nm), nm - 1),
                        ] += 1
    return H.sum(0)


def count(c, x, R=120.0, cs=20.0):
    lo = np.minimum(x.min(0), c.min(0)) - 1.0
    m = np.ceil((np.maximum(x.max(0), c.max(0)) + 1 - lo) / cs).astype(int)
    st, o = fv._cells(x, lo, cs, *m)
    return pairs(c, x[o], st, lo, cs, *m, R, 60, 50)


t = time.time()
g, r, mask, r0, r1 = mocks.sample(name, cap)
np.savez(WORK + 'mock_%s_%s.npz' % (name, cap), g=g, mask=mask)
print(
    '%s %s: %d galaxies, %d random points (made in %.0f s), %d threads'
    % (name, cap, len(g), len(r), time.time() - t, fv.NT),
    flush=True,
)
fv.Region(g[::50], r[::50]).find(2.0)
count(g[:9], g[::50])  # compile first
t = time.time()
A = fv.Region(g, r)
B = fv.Region(g, r, pad=66.3)
B.mps = A.mps
print('set up in %.1f s' % ((time.time() - t) / 2))
for s in (1.0, 0.6):
    t = time.time()
    a = A.find(s)
    t = time.time() - t
    b = B.find(s)
    c = mocks.cover(a['pos'], 30.0, mask, r0, r1) > 0.95
    big = np.argsort(-a['r_core'])[:300]
    d = cKDTree(b['pos']).query(a['pos'])[0]
    print(
        'smoothing %.1f of a spacing (%.1f Mpc/h): %.1f s, %.0f million cells, peak %.1f GB | %d voids, %d clear of the edges | grid moved: found within 5 Mpc/h %.2f, largest 300 %.2f; within 15 Mpc/h %.2f, %.2f'
        % (
            s,
            A.mps,
            t,
            a['cells'] / 1e6,
            gb(),
            len(c),
            c.sum(),
            (d < 5).mean(),
            (d[big] < 5).mean(),
            (d < 15).mean(),
            (d[big] < 15).mean(),
        ),
        flush=True,
    )
t = time.time()
p = count(a['pos'][c], g)
t1 = time.time() - t
t = time.time()
q = count(a['pos'][c], r)
print(
    'pairs out to 120 Mpc/h for %d small voids: %.1e with galaxies in %.1f s, %.1e with random points in %.1f s'
    % (c.sum(), p.sum(), t1, q.sum(), time.time() - t)
)
