"""The AP test of ap_runs.py for density split with less smoothing, to compare it fairly with the finer void lists. ap_split.py <universe> <line of sight>; saves to ap4/"""

import ap_runs
from ap_runs import *
from scipy.ndimage import map_coordinates

ap_runs.O = AP4


def lists(x, Ls, slow=True, rng=None):
    o = {}
    mps = (np.prod(Ls) / len(x)) ** (1 / 3)
    q = np.random.default_rng(7).random((60000, 3)) * Ls
    for s in (0.45, 0.6, 0.8):
        n = [int(np.floor(l / (0.5 * s * mps))) for l in Ls]
        d = lib.smooth(lib.contrast(x, Ls, n), Ls, s * mps)
        o[f'split{s}'] = (q, -map_coordinates(d, (q / (Ls / np.array(n)) - 0.5).T, order=1, mode='grid-wrap'))
    return o


ap_runs.lists = lists
_r = ap_runs.ranks
ap_runs.ranks = lambda name, R: _r('split' if name.startswith('split') else name, R)
if __name__ == '__main__':
    ap_runs.main(sys.argv[1], int(sys.argv[2]))
