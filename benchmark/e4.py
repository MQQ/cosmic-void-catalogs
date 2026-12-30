"""AP: standard template fit on re-found voids, vs smoothing scale and number of centres. A=1 means full response."""

from root import *
from met import *
from fnd import cic, ksm, swater

S = 1.05
ZM = 85.0
eps = 1 - 1 / S
rm = (rb[1:] + rb[:-1]) / 2


def st(x, ax):
    y = np.roll(x, 2 - ax, axis=1).copy()
    y = y[y[:, 2] < L / S]
    y[:, 2] *= S
    return y


base = {p: gal(p, 'g1')[:, :3] % L for p in ('S1', 'S2')}
BX = [(p, ax) for p in ('S1', 'S2') for ax in (0, 1, 2)]
SX = {b: st(base[b[0]], b[1]) for b in BX}
GS = {b: Gal(SX[b]) for b in BX}
rng = np.random.default_rng(0)


def fitA(C, Q, B, m, nb=200):
    """C,Q per void arrays, B block ids. template from the found monopole"""
    ub = np.unique(B)
    n = np.array([(B == u).sum() for u in ub])
    c = np.array([C[B == u].sum(0) for u in ub])
    q = np.array([Q[B == u].sum(0) for u in ub])

    def tem(c0):
        g = np.gradient(c0, np.log(rm))
        return -2 / 3 * eps * g

    T0 = tem(c.sum(0) / n.sum())
    v = q / np.maximum(n, 1)[:, None]
    # shell variance of mean from blocks
    w = 1 / np.maximum(((q - n[:, None] * (q.sum(0) / n.sum())) ** 2).sum(0) / n.sum() ** 2, 1e-12)

    def A(i):
        c0 = c[i].sum(0) / n[i].sum()
        q0 = q[i].sum(0) / n[i].sum()
        T = tem(c0)
        return (w * q0 * T)[m].sum() / (w * T * T)[m].sum()

    a = A(np.arange(len(ub)))
    s = np.std([A(rng.integers(0, len(ub), len(ub))) for _ in range(nb)])
    return a, s


def blk(c, ib):
    return (
        ib * 1000
        + (c[:, 0] // 256).astype(int) * 16
        + (c[:, 1] // 256).astype(int) * 4
        + (c[:, 2] // 256).astype(int)
    )


n = 160
mps = L / 536154 ** (1 / 3)


def run(name, finder, Ns, lo=15, hi=80):
    cats = {b: finder(SX[b]) for b in BX}
    real = {p: finder(base[p]) for p in base}
    for N in Ns:
        CC = []
        QQ = []
        BB = []
        CI = []
        QI = []
        BI = []
        for ib, b in enumerate(BX):
            k = cats[b][:N]
            k = k[(k[:, 2] > ZM) & (k[:, 2] < L - ZM)]
            c, q = GS[b].mult(k, perz=False)
            CC.append(c)
            QQ.append(q)
            BB.append(blk(k, ib))
            a = real[b[0]][:N].copy()
            a[:, :3] = np.roll(a[:, :3], 2 - b[1], axis=1)
            a = a[a[:, 2] < L / S]
            a[:, 2] *= S
            a = a[(a[:, 2] > ZM) & (a[:, 2] < L - ZM)]
            c, q = GS[b].mult(a, perz=False)
            CI.append(c)
            QI.append(q)
            BI.append(blk(a, ib))
        m = (rm > lo) & (rm < hi)
        a, s = fitA(np.concatenate(CC), np.concatenate(QQ), np.concatenate(BB), m)
        ai, si = fitA(np.concatenate(CI), np.concatenate(QI), np.concatenate(BI), m)
        # large r only
        m2 = (rm > 40) & (rm < hi)
        a2, s2 = fitA(np.concatenate(CC), np.concatenate(QQ), np.concatenate(BB), m2)
        print(
            f'{name:12s} N={N:6d} used={len(np.concatenate(BB)):6d} A={a:5.2f}+-{s:.2f} S/N={a/s:5.1f} | ideal A={ai:5.2f}+-{si:.2f} S/N={ai/si:5.1f} | r>40: A={a2:5.2f}+-{s2:.2f}',
            flush=True,
        )


def mk(kind, s):
    def f(x):
        d = cic(x, L, n)
        d = d / d.mean() - 1
        a = swater(x, L, delta=ksm(d, L, s, kind))
        return a[np.argsort(a[:, 4], kind='stable')]

    return f


if __name__ == '__main__':
    for s in (0.5, 0.75, 1.0, 1.25, 1.5):
        run(f'gauss{s}', mk('gauss', s * mps), (1000, 3000, 9000) if s < 1 else (1000, 3000))
    for s in (20.0, 25.0, 30.0):
        run(f'top{s:.0f}', mk('tophat', s), (1000, 3000, 9000))
