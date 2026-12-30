"""Many mocks at once on one large machine. python pilot.py <work> /data <jobs at once> <threads each> ez:1-100 abacus:0-24 patchy:1-100 noise:1-10 real:0-0
Start it again after an interruption: only what is missing gets made. Ends with 'all done' when nothing is missing.
"""

import sys
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

work, folder, n, nt = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
jobs = []
t0 = time.time()
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(folder + '/mocks/logs', exist_ok=True)
os.makedirs(work, exist_ok=True)
for a in sys.argv[5:]:
    w, r = a.split(':')
    lo, hi = (r.split('-') + [r])[:2]
    jobs += [(w, i) for i in range(int(lo), int(hi) + 1)]


def run(j):
    w, i = j
    log = folder + '/mocks/logs/%s%04d.log' % j
    with open(log, 'a') as f:
        c = subprocess.run(
            [sys.executable, here + '/job.py', w, str(i), work, folder],
            stdout=f,
            stderr=f,
            env=dict(
                os.environ,
                NT=str(nt),
                NUMBA_NUM_THREADS=str(nt),
                OMP_NUM_THREADS=str(nt),
                OPENBLAS_NUM_THREADS=str(nt),
            ),
        ).returncode
    done.append(c)
    print(
        '%6.0f s  %s %d %s  (%d of %d)'
        % (time.time() - t0, w, i, 'done' if c == 0 else 'FAILED, see ' + log, len(done), len(jobs)),
        flush=True,
    )
    return c


done = []
with ThreadPoolExecutor(n) as ex:
    bad = sum(c != 0 for c in ex.map(run, jobs))
print('all done, %.0f s' % (time.time() - t0) if not bad else '%d jobs failed' % bad, flush=True)
