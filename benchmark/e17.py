"""A) neighbours in the watershed: 6 (REVOLVER's jozov-grid) or 26.  B) a common radius: is R where the galaxy contrast inside a sphere crosses a fixed level steadier than each code's own radius?"""

from root import *
from met import *
from fnd import cic, ksm, _ws, swater
import fnd


@nb.njit
def ws6(f):
    n = f.shape[0]
    N = n * n * n
    p = np.empty(N, np.int64)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                b = f[i, j, k]
                w = (i * n + j) * n + k
                m = w
                for a, c, e in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    q = f[(i + a) % n, (j + c) % n, (k + e) % n]
                    if q < b:
                        b = q
                        m = (((i + a) % n) * n + (j + c) % n) * n + (k + e) % n
                p[w] = m
    for q in range(N):
        r = q
        while p[r] != r:
            r = p[r]
        s = q
        while p[s] != r:
            t = p[s]
            p[s] = r
            s = t
    return p


rn = np.random.default_rng(1).random((200000, 3)) * L
thr = np.quantile(at(dm('S1', 20), rn), 0.10)
tru = np.load('w/true20_S1.npy')[:1000]
X = {g: gal('S1', g)[:, :3] % L for g in ('g1', 'g2')}
mps = L / 536154 ** (1 / 3)


def run(x, n, W):
    d = ksm(cic(x, L, n) * n**3 / len(x) - 1, L, mps)
    o = fnd._ws
    fnd._ws = W
    a = swater(x, L, delta=d)
    fnd._ws = o
    return a


print('A) smoothing = 1 mean separation')
for n in (102, 206):
    for nm, W in (('6 neighbours', ws6), ('26 neighbours', _ws)):
        a, b = run(X['g1'], n, W), run(X['g2'], n, W)
        y = at(dm('S1', 20), a) < thr
        print(
            f'  cell {L/n:.1f} Mpc/h, {nm:13s}: {len(a)} voids, truly empty {y.mean():.2f} ({y.sum()}), deepest 1000 true voids with a void within 15: {match(tru,a,15.).mean():.2f}, nearest neighbour <10 Mpc/h: {(T(a[:,:3]%L,boxsize=L).query(a[:,:3]%L,k=2)[0][:,1]<10).mean():.2f}'
        )
print(
    'B) scatter of radius between two galaxy samples, same void (centres within 8 Mpc/h), 16-84% half-width of ln ratio'
)


def Rd(x, c, lev, rm=90.0, nbin=180):
    g = Gal(x)
    cnt, _ = pairs(c[:, :3].astype('f8'), g.x, L, g.h, g.n, g.ng, rm, nbin, True)
    r = np.arange(1, nbin + 1) * rm / nbin
    D = np.cumsum(cnt, 1) / (g.nb * 4 / 3 * np.pi * r**3) - 1
    o = np.full(len(c), np.nan)
    for i in range(len(c)):
        k = np.where((D[i, :-1] < lev) & (D[i, 1:] >= lev) & (r[:-1] > 8))[0]
        if len(k):
            o[i] = r[k[-1]] if lev < -0.3 else r[k[0]]
    return o


for f in ('vide', 'voxel', 'swater', 'versus', 'exodus'):
    c0 = 6 if f == 'vide' else 0
    a, b = ld(f, 'S1g1r'), ld(f, 'S1g2r')
    A = np.c_[a[:, c0 : c0 + 3] % L, a[:, 3]]
    B = np.c_[b[:, c0 : c0 + 3] % L, b[:, 3]]
    A = A[np.argsort(-A[:, 3])][:1500]
    q, i = T(B[:, :3], boxsize=L).query(A[:, :3])
    k = q < 8
    u = np.log(B[i[k], 3] / A[k, 3])
    s = [np.subtract(*np.quantile(u, [0.84, 0.16])) / 2]
    for lev in (-0.7, -0.5, -0.4):
        ra, rb_ = Rd(X['g1'], A[k], lev), Rd(X['g2'], B[i[k]], lev)
        v = np.log(rb_ / ra)
        v = v[np.isfinite(v)]
        s.append(np.subtract(*np.quantile(v, [0.84, 0.16])) / 2)
    print(
        f'  {f:7s} pairs {k.sum():4d}: own radius {s[0]:.2f} | sphere at -0.7: {s[1]:.2f}, -0.5: {s[2]:.2f}, -0.4: {s[3]:.2f}',
        flush=True,
    )
