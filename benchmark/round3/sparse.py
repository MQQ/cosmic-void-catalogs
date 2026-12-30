"""How sparse is too sparse? Two galaxy samples of the same matter, our finder on the periodic cube, in redshift space. sparse.py <seed> ...
again: the share of the N largest voids that have one of the other sample's 2N largest within 15 Mpc/h. empty: matter within 20 Mpc/h of the centre is among the emptiest tenth of all places.
"""

import sys
import numpy as np
from where import *
import lib
from lists_table import dedup, again
from scipy.ndimage import map_coordinates

L = 1024.0
Ls = np.array([L] * 3)
V = L**3
TOP = (200, 500, 1000, 2000)
S = [
    ('red galaxies as in the second test, 3.6e-4', 'z50', '1'),
    ('DR1 red below 0.8, BOSS average, 2.2e-4', 'z50', '2'),
    ('sparse parts of both, 1.2e-4', 'z50', '3'),
    ('DR1 red 0.8-1.1, 1.2e-4', 'z95', '4'),
    ('DR1 emission-line 0.8-1.1, 1.4e-4', 'z95', '5'),
    ('DR1 red + emission-line 0.8-1.1, 2.6e-4', 'z95', '45'),
    ('eBOSS red, 5e-5', 'z95', '6'),
    ('DR1 emission-line 1.1-1.6, 9e-5', 'z135', '7'),
    ('DR1 quasars, 2.1e-5', 'z135', '8'),
]


def at(f, c):
    n = np.array(f.shape)
    return map_coordinates(f, (np.mod(c, L) / (L / n) - 0.5).T, order=1, mode='grid-wrap')


def voids(x, sm):
    v, _ = lib.gridws(x, Ls, sig=sm, cell=0.5 * min(sm, 1), full=True)
    c = v['par'][np.argsort(-v['Rc'])]
    return c[dedup(c)]


def matter(p):
    T = lib.smooth(np.load(p + '_d4.npy').astype('f8'), Ls, 20.0, 'tophat')
    return T, np.quantile(at(T, np.random.default_rng(3).random((200000, 3)) * L), 0.1)


if __name__ == '__main__':
    print(
        '%-46s %8s %6s | %s | %s'
        % ('sample', 'spacing', 'voids', '   '.join('N = %-5d' % N for N in TOP), 'voids in random points')
    )
    print(' ' * 64 + '| again empty for each N')
    for name, z, ids in S:
        for sm in (1.0, 0.6):
            rows, nv, rnd = [], [], []
            for s in sys.argv[1:]:
                p = UNI + 'E%s%s' % (s, z)
                T, q10 = matter(p)
                C = {}
                for a in (1, 2):
                    x = np.concatenate([lib.galaxies('%s_g%s%d.f32' % (p, i, a), 2, 1.0)[0] for i in ids])
                    C[a] = voids(x, sm)
                    rnd.append(
                        len(
                            lib.gridws(
                                np.random.default_rng(7 + a).random((len(x), 3)) * L,
                                Ls,
                                sig=sm,
                                cell=0.5 * min(sm, 1),
                                full=True,
                            )[0]['par']
                        )
                    )
                nv.append(np.mean([len(C[1]), len(C[2])]))
                rows.append(
                    [
                        w
                        for N in TOP
                        for w in (
                            (
                                np.mean([again(C[a][:N], C[3 - a][: 2 * N]) for a in C]),
                                np.mean([(at(T, C[a][:N]) < q10).mean() for a in C]),
                            )
                            if min(map(len, C.values())) >= 0.8 * N
                            else (np.nan, np.nan)
                        )
                    ]
                )
            m = np.mean(rows, 0)
            print(
                '%-46s %5.1f    %6.0f | %s | %.0f'
                % (
                    name if sm == 1 else '   small voids, 0.6 of a spacing',
                    (len(x) / V) ** (-1 / 3),
                    np.mean(nv),
                    '   '.join('%.2f %.2f' % tuple(m[2 * i : 2 * i + 2]) for i in range(len(TOP))),
                    np.mean(rnd),
                ),
                flush=True,
            )
    print('pure chance: again %s, empty 0.10' % ' '.join('%.2f' % min(1, 2 * N * 14137 / V) for N in TOP))
