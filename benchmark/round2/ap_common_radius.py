"""Does one common radius help? The AP test of ap_runs.py with every finder's voids ranked by the same spherical radius:
where the mean galaxy density inside a sphere reaches half the average. ap_common_radius.py <universe> <line of sight>; saves to ap3/
"""

import ap_runs
from ap_runs import *

ap_runs.O = AP3


def rhalf(x, Ls, c, level=0.5, smax=60.0, nb=20):
    T = lib.Tracer(x, Ls)
    n = T.count(c, np.arange(len(c)), len(c), smax, nb)[..., 0].cumsum(1)
    r = np.arange(1, nb + 1) * smax / nb
    q = n / (len(x) / np.prod(Ls) * 4 / 3 * np.pi * r**3)
    lo = (q[:, :-1] < level) & (q[:, 1:] >= level)
    any_ = lo.any(1)
    s = nb - 2 - lo[:, ::-1].argmax(1)
    i = np.arange(len(c))
    a, b = q[i, s], q[i, s + 1]
    return np.where(any_, r[s] + (r[s + 1] - r[s]) * (level - a) / np.maximum(b - a, 1e-9), 0.0)


def lists(x, Ls, slow=True, rng=None):
    o = {}
    g, _ = lib.gridws(x, Ls, node=True)
    o['gridh'] = (g['vox'], rhalf(x, Ls, g['vox']))
    for s in (0.6, 1.0):
        g, _ = lib.gridws(x, Ls, sig=s, cell=0.5 * min(s, 1), full=True)
        o[f'own{s}h'] = (g['par'], rhalf(x, Ls, g['par']))
    c, R = exodus(x, Ls)
    o['exodush'] = (c, rhalf(x, Ls, c))
    v = lib.vide(x, Ls)
    o['videh'] = (v['macro'], rhalf(x, Ls, v['macro']))
    o['videCh'] = (v['circ'], rhalf(x, Ls, v['circ']))
    return o


ap_runs.lists = lists
if __name__ == '__main__':
    ap_runs.main(sys.argv[1], int(sys.argv[2]))
