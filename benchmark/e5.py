"""AP response vs galaxy density: union of independent draws from the same matter (same bias 2)."""

from root import *
from met import *
from fnd import cic, ksm, swater

S = 1.05
eps = 1 - 1 / S
rm = (rb[1:] + rb[:-1]) / 2
ZM = 85.0


def st(x, ax):
    y = np.roll(x, 2 - ax, axis=1).copy()
    y = y[y[:, 2] < L / S]
    y[:, 2] *= S
    return y


allg = {p: [gal(p, f'g{i}')[:, :3] % L for i in range(1, 9 if p == 'S1' else 5)] for p in ('S1', 'S2')}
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


def sel(a):
    return a[np.argsort(a[:, 4], kind='stable')]


for mult in (0.5, 1, 2, 4, 8):
    G = {}
    for p in allg:
        if mult > len(allg[p]):
            continue
        G[p] = (
            allg[p][0][rng.random(len(allg[p][0])) < 0.5]
            if mult < 1
            else np.concatenate(allg[p][: int(mult)])
        )
    nd = 5e-4 * mult
    mps = nd ** (-1 / 3)
    for kind, s in (('gauss', 1.0), ('gauss', 1.5), ('gfix', 8.0), ('gfix', 12.6)):
        sg = s * mps if kind == 'gauss' else s
        n = int(min(256, max(128, 2 * round(L / max(sg / 2, 4.0) / 2))))
        if kind == 'gfix' and mult in (0.5,):
            continue
        f = lambda x: sel(swater(x, L, delta=ksm(cic(x, L, n) / (len(x) / n**3) - 1, L, sg)))
        CC = []
        QQ = []
        BB = []
        CI = []
        QI = []
        BI = []
        N = 1500
        for ib, (p, ax) in enumerate([(p, ax) for p in G for ax in (0, 1, 2)]):
            x = st(G[p], ax)
            g = Gal(x)
            k = f(x)[:N]
            k = k[(k[:, 2] > ZM) & (k[:, 2] < L - ZM)]
            c, q = g.mult(k, perz=False)
            CC.append(c)
            QQ.append(q)
            BB.append(blk(k, ib))
            a = f(G[p])[:N].copy()
            a[:, :3] = np.roll(a[:, :3], 2 - ax, axis=1)
            a = a[a[:, 2] < L / S]
            a[:, 2] *= S
            a = a[(a[:, 2] > ZM) & (a[:, 2] < L - ZM)]
            c, q = g.mult(a, perz=False)
            CI.append(c)
            QI.append(q)
            BI.append(blk(a, ib))
        m = (rm > 10) & (rm < 80)
        C, Q, B = map(np.concatenate, (CC, QQ, BB))
        a, s1 = fit(C, Q, B, m)
        a2, s2 = fit(*map(np.concatenate, (CI, QI, BI)), m)
        # truth at centres
        print(
            f'n={nd:.2e} mps={mps:4.1f} {kind}{s:<5} sig={sg:4.1f} used={len(B)} A={a:.2f}+-{s1:.2f} S/N={a/s1:.1f} | ideal {a2:.2f}+-{s2:.2f} S/N={a2/s2:.1f}',
            flush=True,
        )
