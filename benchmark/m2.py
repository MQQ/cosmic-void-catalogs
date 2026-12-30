"""AP response: do re-found void centres follow the galaxies when the line of sight is stretched by 5%?"""

from root import *
from met import *

S = 1.05
ZM = 85.0
fs = sys.argv[1:] or ['vide', 'videC', 'voxel', 'voxelB', 'swater', 'exodus', 'versus', 'dived']


def st(x, ax):
    y = np.roll(x, 2 - ax, axis=1).copy()
    y = y[y[:, 2] < L / S]
    y[:, 2] *= S
    return y


base = {p: gal(p, 'g1')[:, :3] % L for p in ('S1', 'S2')}
N = 1000
GS = {}


def g_st(p, ax):
    if (p, ax) not in GS:
        GS[p, ax] = Gal(st(base[p], ax))
    return GS[p, ax]


rng = np.random.default_rng(0)
print(
    'N per box',
    N,
    '| shells 15-70 Mpc/h | resp = quadrupole of re-found voids projected on ideal; sn = S/N of re-found (ideal)',
)
out = {}
for f in fs:
    QI = []
    QF = []
    CI = []
    CF = []
    same = []
    for p in ('S1', 'S2'):
        A = cat(f, p + 'g1r', N)
        for ax in (0, 1, 2):
            B = cat(f, f'{p}g1a{ax}')
            if A is None or B is None:
                continue
            g = g_st(p, ax)
            a = A.copy()
            a[:, :3] = np.roll(A[:, :3], 2 - ax, axis=1)
            a = a[a[:, 2] < L / S]
            a[:, 2] *= S
            b = B[(B[:, 2] > ZM) & (B[:, 2] < L - ZM)]
            a = a[(a[:, 2] > ZM) & (a[:, 2] < L - ZM)]
            b = b[: len(a)]
            c, q = g.mult(a, perz=False)
            QI.append(q)
            CI.append(c)
            c, q = g.mult(b, perz=False)
            QF.append(q)
            CF.append(c)
            same.append(match(a, cat(f, f'{p}g1a{ax}', 2 * N), 7.5).mean())
    if not QI:
        continue
    qi, qf, ci, cf = map(np.concatenate, (QI, QF, CI, CF))
    m = (rb[1:] > 15) & (rb[1:] <= 70)

    def amp(ii, jj, w):
        I = qi[ii].mean(0)[m]
        F = qf[jj].mean(0)[m]
        return (w * I * F).sum() / (w * I * I).sum()

    vi = qi.var(0)[m] / len(qi)
    vf = qf.var(0)[m] / len(qf)
    w = 1 / vi
    A0 = amp(slice(None), slice(None), w)
    bs = []
    for _ in range(300):
        ii = rng.integers(0, len(qi), len(qi))
        jj = ii % len(qf) if len(qf) == len(qi) else rng.integers(0, len(qf), len(qf))
        bs.append(amp(ii, jj, w))
    sni = np.sqrt(max((qi.mean(0)[m] ** 2 / vi - 1).sum(), 0))
    snf = np.sqrt(max((qf.mean(0)[m] ** 2 / vf - 1).sum(), 0))
    out[f] = dict(
        ci=ci.mean(0),
        cf=cf.mean(0),
        qi=qi.mean(0),
        qf=qf.mean(0),
        ei=np.sqrt(qi.var(0) / len(qi)),
        ef=np.sqrt(qf.var(0) / len(qf)),
    )
    print(
        '%-8s nbox=%d n=%d resp=%.2f+-%.2f  sn ideal %.1f found %.1f | same centre within 7.5: %.2f'
        % (f, len(QI), len(qf), A0, np.std(bs), sni, snf, np.mean(same)),
        flush=True,
    )
np.save('w/ap.npy', out, allow_pickle=True)
r = (rb[1:] + rb[:-1]) / 2
for f in out:
    print(
        f,
        '\n  r ',
        *('%6.1f' % v for v in r[m]),
        '\n  qi',
        *('%6.3f' % v for v in out[f]['qi'][m]),
        '\n  qf',
        *('%6.3f' % v for v in out[f]['qf'][m]),
        '\n  er',
        *('%6.3f' % v for v in out[f]['ef'][m]),
    )
