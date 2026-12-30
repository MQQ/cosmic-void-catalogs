"""AP: find voids with one galaxy set, measure their shape with another independent set of the same matter; and with matter itself."""

from root import *
from met import *
from m3 import st, S, eps

rm = (rb[1:] + rb[:-1]) / 2
ZM = 85.0
rng = np.random.default_rng(0)


def fit(C, Q, B, m):
    ub = np.unique(B)
    n = np.array([(B == u).sum() for u in ub])
    c = np.array([C[B == u].sum(0) for u in ub])
    q = np.array([Q[B == u].sum(0) for u in ub])
    w = 1 / np.maximum(((q - n[:, None] * (q.sum(0) / n.sum())) ** 2).sum(0) / n.sum() ** 2, 1e-12)
    tem = lambda c0: -2 / 3 * eps * np.gradient(c0, np.log(rm))

    def A(i):
        T = tem(c[i].sum(0) / n[i].sum())
        return (w * (q[i].sum(0) / n[i].sum()) * T)[m].sum() / (w * T * T)[m].sum()

    return A(np.arange(len(ub))), np.std([A(rng.integers(0, len(ub), len(ub))) for _ in range(200)])


blk = (
    lambda c, ib: ib * 1000
    + (c[:, 0] // 256).astype(int) * 16
    + (c[:, 1] // 256).astype(int) * 4
    + (c[:, 2] // 256).astype(int)
)
BX = [(p, ax) for p in ('S1', 'S2') for ax in (0, 1, 2)]
oth = {'S1': 'g5', 'S2': 'g3'}
G1 = {b: Gal(st(gal(b[0], 'g1')[:, :3] % L, b[1])) for b in BX}
G2 = {b: Gal(st(gal(b[0], oth[b[0]])[:, :3] % L, b[1])) for b in BX}


def mt(p):
    q = np.fromfile(f'{H}{p}_m.f32', 'f4').reshape(-1, 6)[:, :3].astype('f8') % L
    return q[::3]


MM = {p: mt(p) for p in ('S1', 'S2')}
G3 = {b: Gal(st(MM[b[0]], b[1])) for b in BX}
print('matter points', len(MM['S1']))
m = (rm > 10) & (rm < 80)
for f in ('voxel', 'swater', 'versus', 'exodus'):
    for N in (2000,):
        for nm, GG in (('same galaxies', G1), ('other galaxies', G2), ('matter', G3)):
            CC = []
            QQ = []
            BB = []
            for ib, b in enumerate(BX):
                k = cat(f, f'{b[0]}g1a{b[1]}', N)
                k = k[(k[:, 2] > ZM) & (k[:, 2] < L - ZM)]
                c, q = GG[b].mult(k, perz=False)
                CC.append(c)
                QQ.append(q)
                BB.append(blk(k, ib))
            a, s = fit(*map(np.concatenate, (CC, QQ, BB)), m)
            print(f'{f:7s} N={N} {nm:14s} A={a:.2f}+-{s:.2f} S/N={a/s:.1f}', flush=True)
