"""VIDE 2.0 in its survey mode on the mock that cost.py saved, timed. cost_vide.py <sample> [cap] [threads]"""

import sys
import os
import io
import time
import glob
import shutil
import subprocess
import resource
import contextlib
import numpy as np
import healpy as hp
from where import *
import mocks
from paths import VIDE, BIN  # benchmark/round2

name, cap, nt = sys.argv[1], (sys.argv[2:] + ['NGC'])[0], int((sys.argv[3:] + ['4'])[0])
z0, z1 = mocks.SAMPLES[name][1:3]
m = np.load(WORK + 'mock_%s_%s.npz' % (name, cap))
x = m['g']
n = len(x)
d = WORK + 'vide_%s_%s/' % (name, cap)
shutil.rmtree(d, ignore_errors=True)
os.makedirs(d)
r = np.sqrt((x**2).sum(1))
hp.write_map(d + 'mask.fits', m['mask'].astype(float), dtype=np.float64)
np.savetxt(
    d + 'gal.dat',
    np.c_[
        np.arange(n),
        np.arange(n),
        np.arange(n),
        np.degrees(np.arctan2(x[:, 1], x[:, 0])) % 360,
        np.degrees(np.arcsin(x[:, 2] / r)),
        mocks.red(r) * 299792.458,
        np.ones(n),
        np.ones(n),
    ],
    fmt='%d %d %d %.8f %.8f %.6f %g %g',
)
t = open(VIDE + '/examples/observation/example_observation.py').read()
for p, q in {
    'numThreads = "auto"': f'numThreads = {nt}',
    '"example_observation.dat"': '"gal.dat"',
    'example_observation_mask.fits': 'mask.fits',
    'fullName = "example_observation"': 'fullName = "s"',
    'zBoundary = (0.0, 0.15)': f'zBoundary = ({z0}, {z1})',
    'omegaM = 0.3,': f'omegaM = {mocks.OM},',
}.items():
    assert p in t, p
    t = t.replace(p, q)
open(d + 'p.py', 'w').write(t)
t0 = time.time()
run = subprocess.run(
    [BIN + '/vide', 'p.py'],
    cwd=d,
    capture_output=True,
    text=True,
    env=dict(os.environ, PATH=BIN + ':' + os.environ['PATH']),
)
dt = time.time() - t0
open(d + 'run.log', 'w').write(run.stdout + run.stderr)
s = glob.glob(d + 'sample_*/void_database.out')
u = resource.getrusage(resource.RUSAGE_CHILDREN)
if not s:
    sys.exit('VIDE failed, see ' + d + 'run.log')
from vide.util.catalog_util import loadVoidCatalog

with contextlib.redirect_stdout(io.StringIO()):
    v = loadVoidCatalog(os.path.dirname(s[0])).voids
ok = np.array(v['is_contaminated']) == 0
print(
    'VIDE on %s %s: %d galaxies, %.0f s with %d threads, %.0f CPU seconds, largest process %.1f GB | %d voids, %d clear of the edges by its own flag (%.2f)'
    % (name, cap, n, dt, nt, u.ru_utime + u.ru_stime, u.ru_maxrss / 1e9, len(ok), ok.sum(), ok.mean())
)
