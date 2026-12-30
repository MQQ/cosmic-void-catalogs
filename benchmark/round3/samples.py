"""What each survey sample would give: voids, how many lie clear of the edges, and what our finder costs. samples.py [name ...]
A void is clear of the edges if at least 95% of a sphere of 30 Mpc/h around its centre lies inside the footprint and the redshift limits.
"""

import sys
import os
import time
import resource
import numpy as np
from where import *
import mocks
import fastvoid as fv

os.makedirs(WORK + 'lists', exist_ok=True)
rng = np.random.default_rng(2)
warm = False
print('%d threads' % fv.NT)
for name in sys.argv[1:] or list(mocks.SAMPLES):
    tot, sec, cells = np.zeros(7), 0.0, 0.0
    for cap in ('NGC', 'SGC'):
        g, r, mask, r0, r1 = mocks.sample(name, cap)
        vol = mask.mean() * 4 * np.pi * (r1**3 - r0**3) / 3
        clear = lambda c: mocks.cover(c, 30.0, mask, r0, r1) > 0.95
        if not warm:
            fv.Region(g[::50], r[::50]).find(2.0)
            warm = True  # compile first
        R = fv.Region(g, r)
        R.mps = (vol / len(g)) ** (1 / 3)
        out = [len(g), vol / 1e9, clear(r[rng.integers(0, len(r), 20000)]).mean() * vol / 1e9]
        for s in (1.0, 0.6):
            t = time.time()
            a = R.find(s)
            sec += time.time() - t
            cells = max(cells, a['cells'] / 1e6)
            c = clear(a['pos'])
            out += [len(c), c.sum()]
            np.savez(WORK + 'lists/%s_%s_%.1f.npz' % (name, cap, s), pos=a['pos'], r=a['r_core'], clear=c)
        tot += out
    n = tot[0] / tot[1] / 1e9
    z = mocks.SAMPLES[name][1:3]
    print(
        '%-8s z %.1f-%.2f: %8d galaxies in %5.2f (Gpc/h)^3, %.2e per (Mpc/h)^3, spacing %.1f | volume clear of the edges %.2f | large voids %6d, clear %6d (%.2f) | small voids %6d, clear %6d (%.2f) | finder %.0f s, largest grid %.0f million cells, peak so far %.1f GB'
        % (
            name,
            *z,
            tot[0],
            tot[1],
            n,
            n ** (-1 / 3),
            tot[2] / tot[1],
            tot[3],
            tot[4],
            tot[4] / tot[3],
            tot[5],
            tot[6],
            tot[6] / tot[5],
            sec,
            cells,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
        ),
        flush=True,
    )
