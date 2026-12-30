"""Edge test for our layer with less smoothing (0.6 of the galaxy spacing), and for its 30 Mpc/h edge flag. edge_fine.py <universes...>"""

import sys
from edge import *
from voidlayer import Survey

for u in sys.argv[1:]:
    Ls = np.array([L] * 3)
    x0, _ = lib.galaxies(UNI + '%s_g1.f32' % u, 2, 0.0)
    g, _ = lib.gridws(x0, Ls, sig=0.6, cell=0.3, full=True)
    F, i = copies(g['par'])
    RF = g['Rc'][i]
    for case, kind, dil in (
        ('plain edges', 'full', False),
        ('DR1-like footprint', 'patchy', False),
        ('DR1-like footprint and completeness', 'patchy', True),
    ):
        m = footprint(kind)
        x, y = mock(u, 'g1', m, dil, nr=30)
        t = time.time()
        v = Survey(x, y, smooth=0.6 * 3.6e-4 ** (-1 / 3)).find()
        c, R = v['pos'], v['r_core']
        t = time.time() - t
        ins = comp(F, m) > 0
        F1, R1 = F[ins], RF[ins]
        o = np.argsort(-R)[: len(R) // 3]
        oF = np.argsort(-R1)[: len(R1) // 3]
        q, qF = cover(c, m, 30), cover(F1, m, 30)
        d = 10
        print(
            '%s %-36s usable %5d of %5d | right within %d Mpc/h %.2f, largest third %.2f, edge-free %.2f | recovered %.2f, largest third %.2f, edge-free %.2f | %.0f s'
            % (
                u,
                case,
                len(c),
                len(F1),
                d,
                near(c, F, d).mean(),
                near(c[o], F, d).mean(),
                near(c[q > 0.95], F, d).mean(),
                near(F1, c, d).mean(),
                near(F1[oF], c, d).mean(),
                near(F1[qF > 0.95], c, d).mean(),
                t,
            ),
            flush=True,
        )
