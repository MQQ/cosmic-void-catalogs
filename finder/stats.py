"""Galaxies stacked around voids: how many there are, and how many are expected, by the void's size, the distance, and the angle to the line of sight.

    s = stack(p, table)      p from surveys.load, table from catalog.py     ->  dict of arrays; save them, add them up over caps and mocks, then divide

Sizes are r_half in galaxy spacings, cut at SIZES. Distances go to 150 Mpc/h in steps of 3, mu = |cos of the angle| to 1 in 20 steps.
"""

import numpy as np
import numba as nb
import voids

SIZES = np.array([0, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 99.0])
DR, NR, NMU = 3.0, 50, 20


@nb.njit(cache=True, parallel=True)
def _stack(c, cl, ncl, x, w, st, lo, cs, m0, m1, m2, dr, nr, nmu, nt):
    H = np.zeros((nt, ncl, nr, nmu))
    R = dr * nr
    s = int(np.ceil(R / cs))
    for t in nb.prange(nt):
        for v in range(t, len(c), nt):
            d = np.sqrt((c[v] ** 2).sum())
            n0 = c[v, 0] / d
            n1 = c[v, 1] / d
            n2 = c[v, 2] / d
            a0 = int((c[v, 0] - lo[0]) / cs)
            b0 = int((c[v, 1] - lo[1]) / cs)
            c0 = int((c[v, 2] - lo[2]) / cs)
            for a in range(max(a0 - s, 0), min(a0 + s + 1, m0)):
                for b in range(max(b0 - s, 0), min(b0 + s + 1, m1)):
                    q0 = (a * m1 + b) * m2
                    u0 = max(c0 - s, 0)
                    u1 = min(c0 + s + 1, m2)
                    if u1 <= u0:
                        continue
                    for q in range(st[q0 + u0], st[q0 + u1]):
                        e0 = x[q, 0] - c[v, 0]
                        e1 = x[q, 1] - c[v, 1]
                        e2 = x[q, 2] - c[v, 2]
                        r = np.sqrt(e0 * e0 + e1 * e1 + e2 * e2)
                        if r < R:
                            H[
                                t,
                                cl[v],
                                int(r / dr),
                                min(int(abs(e0 * n0 + e1 * n1 + e2 * n2) / max(r, 1e-9) * nmu), nmu - 1),
                            ] += w[q]
    return H


def stack(p, t, thin=2):
    """voids clear of the edges. Every second random point is enough"""
    ok = np.asarray(t['clear'])
    size = np.asarray(t['r_half'], 'f8') / t.meta['SPACING']
    ok = ok & np.isfinite(size)
    c = np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1)[ok]
    cl = np.digitize(size[ok], SIZES) - 1
    n = len(SIZES) - 1
    out = dict(
        voids=np.bincount(cl, minlength=n),
        size=np.bincount(cl, size[ok], n),
        z=np.bincount(cl, np.asarray(t['z'], 'f8')[ok], n),
    )
    if not len(c):
        return dict(out, D=np.zeros((n, NR, NMU), 'f4'), R=np.zeros((n, NR, NMU), 'f4'))
    for k, x, w in (('D', p.g, p.wg), ('R', p.r[::thin], p.wr[::thin] * p.wr.sum() / p.wr[::thin].sum())):
        lo = np.minimum(x.min(0), c.min(0)) - 1.0
        cs = 30.0
        m = np.ceil((np.maximum(x.max(0), c.max(0)) + 1 - lo) / cs).astype(int)
        st, o = voids._cells(x, lo, cs, *m)
        out[k] = (
            _stack(c, cl, n, x[o], np.asarray(w)[o], st, lo, cs, *m, DR, NR, NMU, voids.NT)
            .sum(0)
            .astype('f4')
        )
    return out
