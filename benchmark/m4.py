"""Stacking power: S/N of a noise-dominated stack (lensing, SZ, FRB style) on void positions = correlation of the void weight map with the true projected matter.
Compare lists: all equal, the usual cut, and weights from expected depth (trained on S2 -> applied to S1, and the reverse).
"""

from root import *
from met import *
from fnd import cic, ksm
from scipy.ndimage import map_coordinates
import scipy.fft as sf

n = 160
RS = (15.0, 20.0, 30.0, 45.0)


def feat(x, c):
    d = cic(x % L, L, n)
    d = d / d.mean() - 1
    return np.stack(
        [
            map_coordinates(
                ksm(d, L, q, 'tophat'), (c[:, :3] % L / (L / n) - 0.5).T, order=1, mode='grid-wrap'
            )
            for q in RS
        ],
        1,
    )


X = {p: gal(p, 'g1')[:, :3] % L for p in ('S1', 'S2')}
M = {}
for p in ('S1', 'S2'):
    r = np.load(f'{H}w/dm_{p}_20.npy')
    M[p] = np.load(f'{H}w/dm_{p}_15.npy') if os.path.exists(f'{H}w/dm_{p}_15.npy') else dm(p, 15)
    M[p] = [M[p].mean(a) for a in (0, 1, 2)]  # projected matter (15 Mpc/h smoothing kept: signal map)
k = np.fft.fftfreq(256, L / 256) * 2 * np.pi
kz = np.fft.rfftfreq(256, L / 256) * 2 * np.pi
K = np.sqrt(k[:, None] ** 2 + kz**2)


def sn(p, c, w, Ra=15.0):
    from scipy.special import j1

    q = K * Ra
    q[0, 0] = 1
    W = 2 * j1(q) / q
    W[0, 0] = 1
    o = []
    for a in range(3):
        ij = np.floor(np.delete(c[:, :3] % L, a, 1) / (L / 256)).astype(int) % 256
        m = np.zeros((256, 256))
        np.add.at(m, (ij[:, 0], ij[:, 1]), w)
        m -= m.mean()
        m = sf.irfft2(sf.rfft2(m) * W, s=(256, 256))
        o.append(-(m * M[p][a]).sum() / np.sqrt((m**2).sum() * (M[p][a] ** 2).sum()))
    return np.mean(o)


def load(f, p):
    base = {'videC': 'vide'}.get(f, f)
    a = ld(base, p + 'g1r')
    c0 = 6 if f == 'videC' else 0
    return np.c_[a[:, c0 : c0 + 3] % L, a[:, 3]], a


mps = L / 536154 ** (1 / 3)


def go(f, cut=None, nm=''):
    out = {}
    for p, o in (('S1', 'S2'), ('S2', 'S1')):
        c, a = load(f, p)
        co, ao = load(f, o)
        F = feat(X[p], c)
        Fo = feat(X[o], co)
        yo = at(dm(o, 20), co)
        A = np.c_[np.ones(len(Fo)), Fo, Fo**2, np.log(co[:, 3])]
        be = np.linalg.lstsq(A, yo, rcond=None)[0]
        e = -(np.c_[np.ones(len(F)), F, F**2, np.log(c[:, 3])] @ be)
        L_ = {
            'all, equal': (c, np.ones(len(c))),
            'weight = expected depth': (c, np.clip(e, 0, None)),
            'R>2 mean sep': (c[c[:, 3] > 2 * mps], np.ones((c[:, 3] > 2 * mps).sum())),
        }
        for N in (500, 1000, 2000):
            if len(c) > N:
                L_[f'largest {N}'] = (c[np.argsort(-c[:, 3])[:N]], np.ones(N))
                q = np.argsort(-e)[:N]
                L_[f'best {N} by score'] = (c[q], np.ones(N))
        if cut:
            for kk, fn in cut.items():
                s = fn(a)
                L_[kk] = (c[s], np.ones(s.sum()))
        for kk, (cc, w) in L_.items():
            out.setdefault(kk, []).append((sn(p, cc, w), len(cc)))
    print(f)
    [
        print(f'   {kk:26s} S/N {np.mean([v[0] for v in u]):.3f}  N={np.mean([v[1] for v in u]):.0f}')
        for kk, u in out.items()
    ]


if __name__ == '__main__':
    go(
        'videC',
        {'ZOBOV contrast >1.57': lambda a: a[:, 4] > 1.57, 'core density <0.2': lambda a: a[:, 5] < 0.2},
    )
    go('vide', {'ZOBOV contrast >1.57': lambda a: a[:, 4] > 1.57})
    for f in ('voxel', 'swater', 'exodus', 'versus'):
        go(f)
    # ceiling: the galaxy map itself, and the true minima
    for p in ('S1',):
        d = cic(X[p], L, 256)
        d = d / d.mean() - 1
        t = np.load(f'w/true20_{p}.npy')
        print(
            'true matter minima, top 2000:',
            round(sn(p, t[np.argsort(t[:, 4])[:2000]], np.ones(2000)), 3),
            ' all galaxies as (negative) weights:',
            round(-sn(p, X[p], np.ones(len(X[p]))), 3),
        )
