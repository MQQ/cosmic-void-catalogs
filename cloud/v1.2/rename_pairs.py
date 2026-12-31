"""The same as rename.py for the lists of pairs of surveys (pairs.py), whose columns lie in .npz files under names such as w150 and other_e451: the last figure is the side.

python rename_pairs.py <folder>"""

import glob
import os
import re
import sys
import numpy as np

new = lambda k: re.sub(
    r'^((?:other_)?[nwe])(15|45)([01])$', lambda m: m[1] + {'15': '16', '45': '44'}[m[2]] + m[3], k
)
n = 0
for f in sorted(glob.glob(sys.argv[1] + '/**/*.npz', recursive=True)):
    q = dict(np.load(f))
    r = {new(k): v for k, v in q.items()}
    assert len(r) == len(q)
    if list(r) != list(q):
        np.savez(f + '.tmp.npz', **r)
        os.rename(f + '.tmp.npz', f)
        n += 1
print(n, 'files changed')
