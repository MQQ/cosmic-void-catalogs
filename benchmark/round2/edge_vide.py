"""Does our edge flag work for VIDE's voids too? edge_vide.py <universes...>, after edge.py.
VIDE 2.0's own flag drops a void when its basin holds galaxies next to the edge. Ours looks at the 30 Mpc/h sphere around the centre.
"""

import sys
import contextlib
import io
from edge import *
from vide.util.catalog_util import loadVoidCatalog

Ls = np.array([L] * 3)
tot = {}
for u in sys.argv[1:]:
    x0, _ = lib.galaxies(UNI + '%s_g1.f32' % u, 2, 0.0)
    v = lib.vide(x0, Ls)
    F, i = copies(v['macro'])
    for case, kind, dil in (
        ('plain edges', 'full', False),
        ('DR1-like footprint', 'patchy', False),
        ('DR1-like footprint and completeness', 'patchy', True),
    ):
        m = footprint(kind)
        f = F[comp(F, m) > 0]
        qf = cover(f, m, 30)
        with contextlib.redirect_stdout(io.StringIO()):
            z = loadVoidCatalog(glob.glob(f'{W}vide_{u}_{case[:3]}{int(dil)}{kind}/sample_*')[0]).voids
        c = np.array(z['macrocenter'], float) + OBS
        ok = np.array(z['is_contaminated']) == 0
        q = cover(c, m, 30)
        good = near(c, F, 15)
        for nm, k in (
            ('all voids', np.ones(len(c), bool)),
            ("VIDE's own flag", ok),
            ('30 Mpc/h sphere at least 85% inside', q >= 0.85),
            ('30 Mpc/h sphere at least 95% inside', q >= 0.95),
            ('30 Mpc/h sphere 99.9% inside', q >= 0.999),
        ):
            h = near(f, c[k], 15)
            tot.setdefault((case, nm), []).append(
                (h.mean(), h[qf >= 0.95].mean(), good[k].mean(), k.sum(), len(f))
            )
print(
    '%d universes. Well inside: the void itself has at least 95%% of a 30 Mpc/h sphere in the survey'
    % len(sys.argv[1:])
)
for (case, nm), r in tot.items():
    print(
        '%-36s %-38s kept %.2f, well inside %.2f | right %.2f | %5d voids, %5d without edges'
        % (case, nm, *np.mean(r, 0))
    )
