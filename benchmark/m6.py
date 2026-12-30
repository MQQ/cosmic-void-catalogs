"""stacking power of the ORIGINAL ZOBOV 2-sigma cut (526/546 voids), same measure as m4"""

import io
import contextlib

with contextlib.redirect_stdout(io.StringIO()):
    from m4 import *
r = {}
for p, o in (('S1', 'S2'), ('S2', 'S1')):

    def ld_(q):
        a = np.loadtxt(f'w/zob_{q}/rawZOBOV/h{q}.txt', skiprows=2)
        c = np.loadtxt(f'w/zob_{q}/zobov-Voids_cat.txt')
        ix = {int(v): i for i, v in enumerate(a[:, 0])}
        a = a[[ix[int(v)] for v in c[:, 0]]]
        return np.c_[c[:, 1:4] % L, c[:, 4]], a

    c, a = ld_(p)
    co, _ = ld_(o)
    F, Fo = feat(X[p], c), feat(X[o], co)
    yo = at(dm(o, 20), co)
    D = lambda F, c: np.c_[np.ones(len(F)), F, F**2, np.log(c[:, 3])]
    e = -(D(F, c) @ np.linalg.lstsq(D(Fo, co), yo, rcond=None)[0])
    k2 = (a[:, 10] < 0.0455) & (a[:, 3] < 1)
    k3 = (a[:, 10] < 0.0027) & (a[:, 3] < 1)
    one = np.ones
    n = k2.sum()
    b = np.argsort(-e)[:n]
    for nm, (cc, w) in {
        'all equal': (c, one(len(c))),
        'weighted': (c, np.clip(e, 0, None)),
        '2 sigma cut': (c[k2], one(k2.sum())),
        '2 sigma cut, weighted': (c[k2], np.clip(e, 0, None)[k2]),
        '3 sigma cut': (c[k3], one(k3.sum())),
        'same number, best score': (c[b], one(n)),
    }.items():
        r.setdefault(nm, []).append((sn(p, cc, w), len(cc)))
for k, v in r.items():
    print(f'{k:26s}', ' '.join('%.3f (%d)' % q for q in v), 'mean %.3f' % np.mean([q[0] for q in v]))
