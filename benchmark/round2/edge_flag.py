"""Which edge flag tells good voids from bad ones near a survey edge? edge_flag.py <universes...>"""

import sys
from edge import *

tot = {}
for u in sys.argv[1:]:
    Ls = np.array([L] * 3)
    x0, _ = lib.galaxies(UNI + '%s_g1.f32' % u, 2, 0.0)
    g, _ = lib.gridws(x0, Ls, cell=0.5, full=True)
    F, i = copies(g['par'])
    RF = g['Rc'][i]
    for case, kind, dil in (
        ('plain', 'full', False),
        ('DR1-like', 'patchy', False),
        ('DR1-like + completeness', 'patchy', True),
    ):
        m = footprint(kind)
        x, y = mock(u, 'g1', m, dil)
        v = run_layer(x, y)
        c = v['pos']
        good = near(c, F, 15)
        ins = comp(F, m) > 0
        f1 = F[ins]
        for R in (20, 30, 40, 50):
            q = cover(c, m, R)
            qf = cover(f1, m, R)
            for a, b in ((0, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 0.999), (0.999, 1.1)):
                k = (q >= a) & (q < b)
                kf = (qf >= a) & (qf < b)
                tot.setdefault((case, R, a, b), []).append(
                    (good[k].sum(), k.sum(), near(f1[kf], c, 15).sum(), kf.sum())
                )
for (case, R, a, b), t in tot.items():
    t = np.sum(t, 0)
    print(
        '%-24s share of a %d Mpc/h sphere inside the survey %.3f-%.3f: voids %5d, right %.2f | full-box voids %5d, recovered %.2f'
        % (case, R, a, min(b, 1), t[1], t[0] / max(t[1], 1), t[3], t[2] / max(t[3], 1))
    )
