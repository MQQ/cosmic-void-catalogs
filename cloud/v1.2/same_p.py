import sys
import glob
import os
import numpy as np
import truth
from astropy.table import Table

for folder, sets in (
    ('/data', ('catalogs', 'mocks/r00/0012', 'mocks/ez/0007', 'mocks/patchy/0011', 'mocks/abacus/0003')),
    ('/data/flat64', ('catalogs', 'mocks/r00/0012', 'mocks/ez/0007', 'mocks/patchy/0011')),
):
    C = truth.chances(folder)
    for s in sets:
        w = 0
        k_ = 0
        miss = []
        for f in sorted(glob.glob('%s/%s/*_?GC_*.fits' % (folder, s))):
            n, c, k = os.path.basename(f)[:-5].split('_')
            t = Table.read(f)
            if 'p_empty' not in t.colnames or n not in C[k]:
                miss.append(os.path.basename(f)[:-5])
                continue
            p = C[k][n](truth.clues(t))
            w = max(w, np.abs(p - np.asarray(t['p_empty'], 'f8')).max()) if len(t) else w
            k_ += len(t)
        print(
            folder,
            s,
            k_,
            'voids, the stored chance and the one computed now differ by at most %.1e' % w,
            'without:',
            miss,
        )
