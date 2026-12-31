# The error that the test set added (others.py raise, 29 December 2026) stays as it was found: the test set is not read again
import sys
import numpy as np

old, new = (dict(np.load(f)) for f in sys.argv[1:3])
for k in ('growth', 'stretch'):
    print(
        k,
        'by sample: version 1.1',
        old[k].round(4),
        '| 1.2',
        new[k].round(4),
        '| the same in all samples:',
        old[k + '_shared'],
    )
    new[k + '_shared'] = old[k + '_shared']
np.savez(sys.argv[2], **new)
