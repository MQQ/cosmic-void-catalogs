"""Averages of edge.py over the universes."""

import pickle
import glob
import numpy as np
from paths import *

f = sorted(glob.glob(EDGE + 'edge_U*.pkl'))
D = [pickle.load(open(q, 'rb')) for q in f]
print(len(f), 'universes')
for case in D[0]:
    print(case)
    for nm in D[0][case]:
        r = {k: np.mean([d[case][nm][k] for d in D if nm in d[case]]) for k in D[0][case][nm]}
        e = np.std([d[case][nm]['rec15'] for d in D if nm in d[case]]) / max(1, len(D) - 1) ** 0.5
        print(
            '  %-24s usable %5.0f of %5.0f | right %.2f (big %.2f) | recovered %.2f +- %.3f (big %.2f, far from edges %.2f) | %.0f s'
            % (
                nm,
                r['n'],
                r['nref'],
                r['pure15'],
                r['bigpure15'],
                r['rec15'],
                e,
                r['bigrec15'],
                r['deep'],
                r['sec'],
            )
        )
