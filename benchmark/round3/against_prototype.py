"""The fast finder against prototype/voidlayer.py on one mock survey"""

import time
import numpy as np
from where import *
import mocks
import fastvoid as fv
from voidlayer import Survey
from scipy.spatial import cKDTree

g, r = mocks.make('BGS', 'SGC', 0.1, 0.3, [mocks.G + 'z50_g11.f32', mocks.G + 'z50_g12.f32'])
fv.Region(g[::50], r[::50]).find(2.0)
t = time.time()
R = fv.Region(g, r)
a = R.find(1.0)
t1 = time.time() - t
t = time.time()
S = Survey(g, r, smooth=R.mps)
b = S.find()
t2 = time.time() - t
o = np.argsort(-a['r_core'])[:200]
d = cKDTree(b['pos']).query(a['pos'][o])[0]
print(
    '%d galaxies | fast: %.1f s, %.1f million cells, %d voids | prototype: %.1f s, %.1f million cells, %d voids | largest 200 of the fast list: %.2f have a prototype void within 5 Mpc/h, median distance %.2f'
    % (
        len(g),
        t1,
        a['cells'] / 1e6,
        len(a['pos']),
        t2,
        S.n**3 / 1e6,
        len(b['pos']),
        (d < 5).mean(),
        np.median(d),
    )
)
