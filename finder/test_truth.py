"""Is the new finder as good as the one of benchmark/round3 at finding truly empty places? test_truth.py <sample> <universe> ..., on simulated surveys with DR1's footprint
(data/round3). Truly empty: the matter within 20 Mpc/h of the centre is among the emptiest tenth of all places. Both finders use the same galaxies and the same smoothing.
"""

import sys
import os
import time
import warnings
import numpy as np

sys.path.append(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'benchmark', 'round3')
)
warnings.simplefilter('ignore')
import voids
from outline import Outline
from where import *
import patchy
import fastvoid as fv
from sparse import at, matter
from scipy.spatial import cKDTree

name = sys.argv[1]
z = 'z95' if name in ('LRG3', 'LRG+ELG') else 'z50'
out = {}
for u in sys.argv[2:]:
    T, q10 = matter(UNI + 'E' + u + z)
    for cap in ('NGC', 'SGC'):
        (_, _, g, r), F, n, r0, r1 = patchy.skies(name, cap, 'E' + u)
        O = Outline(n > 0, r0, r1)
        S = voids.Sample(g, r, outline=O)
        P = fv.Region(g, r)
        for sm in (1.0, 0.6):
            sig = sm * S.spacing
            P.mps = S.spacing
            a, b = P.find(sm), S.find(sigma=sig)
            near = cKDTree(b['pos']).query(a['pos'])[0]
            for nm, v in (('round 3', a), ('new', b)):
                k = (O.cover(v['pos'], 30.0) > 0.95) & O.inside(v['pos'])
                c = v['pos'][k]
                o = np.argsort(-v['r_core'][k])
                out.setdefault((sm, nm), []).append(
                    (at(T, c[o]) < q10, at(T, c[o]), (near[k][o] < 5) if nm == 'round 3' else np.ones(len(o)))
                )
    print('universe', u, 'done', flush=True)
print(
    '%s, clear of the edges | voids per universe | truly empty: all, largest half, largest quarter, largest tenth | mean matter contrast within 20 Mpc/h: all, largest quarter | in the other list within 5 Mpc/h'
    % name
)
for (sm, nm), v in out.items():
    f = lambda i, q: np.concatenate([x[i][: int(np.ceil(len(x[i]) * q))] for x in v])
    print(
        '%-5s %-8s | %6.0f | %.3f %.3f %.3f %.3f | %.3f %.3f | %.3f'
        % (
            'large' if sm == 1 else 'small',
            nm,
            len(f(0, 1)) / len(sys.argv[2:]),
            f(0, 1).mean(),
            f(0, 0.5).mean(),
            f(0, 0.25).mean(),
            f(0, 0.1).mean(),
            f(1, 1).mean(),
            f(1, 0.25).mean(),
            f(2, 1).mean(),
        )
    )
