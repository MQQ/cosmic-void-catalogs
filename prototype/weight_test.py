"""Do galaxy weights work in the prototype? One mock survey, with 40% of the galaxies removed on one side.

A galaxy that stands for more than itself gets a weight above 1. With weights, the thinned side should look
as empty or as full as it did before the thinning. Run it from anywhere: python weight_test.py
"""

import numpy as np
from scipy.spatial import cKDTree
from demo import mock
from voidlayer import Survey

gal, ran, _ = mock(1)
rng = np.random.default_rng(5)
full = Survey(gal, ran)
voids, smooth = full.find(), full.smooth
keep_chance = np.where(gal[:, 0] > 320, 0.6, 1.0)
kept = rng.random(len(gal)) < keep_chance
runs = {
    'all galaxies': Survey(gal, ran, smooth=smooth),
    'thinned, weighted': Survey(gal[kept], ran, 1 / keep_chance[kept], smooth=smooth),
    'thinned, no weights': Survey(gal[kept], ran, None, smooth=smooth),
}
for name, s in runs.items():
    thinned = (np.arange(s.n) + 0.5) * s.h + s.origin[0] > 340
    d = np.where(s.ok, s.delta, np.nan)
    pos = s.find()['pos']
    near = cKDTree(pos).query(voids['pos'])[0] < 15
    print(
        f'{name:20s} mean contrast on the thinned side {np.nanmean(d[thinned]):6.3f}, on the other {np.nanmean(d[~thinned]):6.3f}'
        f' | {len(pos)} voids, {near.mean():.0%} of the original ones within 15 Mpc/h'
    )
same = Survey(gal, ran, np.full(len(gal), 2.0), np.full(len(ran), 3.0), smooth=smooth).find()['pos']
print(
    'equal weights for every galaxy change nothing:',
    len(same) == len(voids['pos']) and np.allclose(same, voids['pos']),
)
