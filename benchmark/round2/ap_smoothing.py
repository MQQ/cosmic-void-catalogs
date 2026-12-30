"""The AP test of ap_runs.py for other smoothing lengths of the grid watershed. ap_smoothing.py <universe> <line of sight>; saves to ap2/"""

import ap_runs
from ap_runs import *

ap_runs.O = AP2


def lists(x, Ls, slow=True, rng=None):
    o = {}
    for s in (0.3, 0.45, 0.8):
        g, _ = lib.gridws(x, Ls, sig=s, cell=0.5 * min(s, 1), full=True)
        o[f'own{s}'] = (g['par'], g['Rc'])
    return o


ap_runs.lists = lists
if __name__ == '__main__':
    ap_runs.main(sys.argv[1], int(sys.argv[2]))
