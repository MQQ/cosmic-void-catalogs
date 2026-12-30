"""Galaxy bias of a sample. usage: bias.py S1 g1 [g2 ...]"""

from root import *
import numpy as np
import sys
from pk import pk

pre, N, L = sys.argv[1], 512, 1024.0
r = np.fromfile(pre + '_rho.f32', 'f4').reshape(N, N, N)
m = r.reshape(128, 4, 128, 4, 128, 4).mean((1, 3, 5))
dm = m / m.mean() - 1
for g in sys.argv[2:]:
    p = np.fromfile(f'{pre}_{g}.f32', 'f4').reshape(-1, 6)
    for lab, x in (('real', p[:, :3]), ('zsp', p[:, :3] + p[:, 3:] * [0, 0, 1])):
        i = np.floor((x % L) / (L / 128)).astype(int) % 128
        d = np.bincount(i[:, 0] * 128 * 128 + i[:, 1] * 128 + i[:, 2], minlength=128**3).reshape(
            128, 128, 128
        )
        d = d / d.mean() - 1
        k, pm = pk(dm, L, 30)
        _, pg = pk(d, L, 30)
        _, ps = pk(d + dm, L, 30)
        px = (ps - pg - pm) / 2
        print(
            g,
            lab,
            len(x),
            'b_x',
            np.round((px / pm)[1:8], 2),
            'k',
            np.round(k[1:8], 3),
            'P/shot',
            np.round((pg * len(x) / L**3)[1:8], 1),
        )
