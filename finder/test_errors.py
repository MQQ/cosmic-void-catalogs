"""Are the errors of the lensing and of the cooling right? Our own 40 surveys have no part in the real maps of the CMB. So the amplitudes that they show there are chance alone, and must scatter by as much as the errors say.

    python test_errors.py /data        after cross.py mocks and real, for kappa and isw (the usual maps)

Only the scatter around the mean of the 40 is printed. The mean itself is the level of the maps, which cross.py subtracts.
"""

import sys
import numpy as np
import cross
from cross import MAPS, SAMPLES, GROUPS, rows, total

if __name__ == '__main__':
    folder = sys.argv[-1]
    for what, name in (('kappa', 'lensing'), ('isw', 'cooling')):
        q = np.load(cross.named(folder, 'scatter', what))
        R = np.load(cross.named(folder, 'real', what))
        Y = []
        for n in SAMPLES:
            X, use = rows(q, what, n)
            w = total(X[:, use])[0]
            Y.append(
                np.concatenate([q['%s_%s_r00' % (m, n)][:, :2, :, 0] for m in MAPS[what]], 1).reshape(40, -1)[
                    :, use
                ]
                @ w
            )
        Y = np.array(Y)
        print(
            '%s by sample, the scatter of our surveys over the error from chance: ' % name
            + ' '.join('%s %.2f' % (n, y.std(ddof=1) / R[n][2]) for n, y in zip(SAMPLES, Y))
        )
        for g in GROUPS:
            names = [str(x) for x in R[g + '_names']]
            y = R[g + '_weights'][: len(names)] @ Y[[SAMPLES.index(n) for n in names]]
            s = y.std(ddof=1)
            e = R[g + '_parts'][0]
            print(
                '%s, %-8s our surveys scatter by %.3f, the error from chance is %.3f, ratio %.2f ± %.2f'
                % (name, g, s, e, s / e, s / e / 78**0.5),
                flush=True,
            )
