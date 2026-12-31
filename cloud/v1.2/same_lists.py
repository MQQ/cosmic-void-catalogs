"""Are the lists of two unpacked packages the same but for the names of six columns and the version? python same_lists.py <old> <new> [some]"""

import sys
import glob
import os
import random
import numpy as np
from astropy.io import fits

a, b = sys.argv[1:3]
F = sorted(os.path.relpath(os.path.join(d, x), a) for d, _, X in os.walk(a) for x in X)
G = sorted(os.path.relpath(os.path.join(d, x), b) for d, _, X in os.walk(b) for x in X)
assert F == G, 'other files'
random.seed(1)
S = F if len(sys.argv) < 4 else random.sample(F, min(int(sys.argv[3]), len(F)))
n = c = 0
new = {'%s%s' % (k, u): '%s%s' % (k, v) for k in 'nwe' for u, v in (('15', '16'), ('45', '44'))}
for f in S:
    if f.endswith('.fits'):
        x, y = fits.open(a + '/' + f), fits.open(b + '/' + f)
        assert len(x) == len(y)
        for p, q in zip(x[1:], y[1:]):
            assert [new.get(k, k) for k in p.columns.names] == list(q.columns.names), f
            assert p.data.tobytes() == q.data.tobytes(), f
            assert q.header.get('VERSION', '1.2') == '1.2', f
            c += len(p.data)
        n += 1
    else:
        assert open(a + '/' + f, 'rb').read() == open(b + '/' + f, 'rb').read(), f
print(len(S), 'files compared,', n, 'of them lists with', c, 'voids: the same')
