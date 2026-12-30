"""AP response with stacking in units of the void radius (s/R), barycentres etc. Template = found monopole (standard)"""

from root import *
from met import *

S = 1.05
eps = 1 - 1 / S
XM = 2.5
NX = 25
xb = np.arange(NX + 1) * XM / NX
xm = (xb[1:] + xb[:-1]) / 2


@nb.njit(fastmath=True)
def pairsR(c, R, x, L, head, nxt, ng, xmax, nbin, dens):
    n = len(c)
    cnt = np.zeros((n, nbin))
    l2 = np.zeros((n, nbin))
    w = L / ng
    for i in range(n):
        rmax = xmax * R[i]
        k = int(np.ceil(rmax / w))
        ic = [int(c[i, 0] / w) % ng, int(c[i, 1] / w) % ng, int(c[i, 2] / w) % ng]
        for a in range(-k, k + 1):
            for b in range(-k, k + 1):
                for d in range(-k, k + 1):
                    q = ic[2] + d
                    if q < 0 or q >= ng:
                        continue
                    j = head[((ic[0] + a) % ng) * ng * ng + ((ic[1] + b) % ng) * ng + q]
                    while j >= 0:
                        dx = x[j, 0] - c[i, 0]
                        dy = x[j, 1] - c[i, 1]
                        dz = x[j, 2] - c[i, 2]
                        dx -= L * np.round(dx / L)
                        dy -= L * np.round(dy / L)
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 < rmax * rmax and r2 > 1e-12:
                            m = int(np.sqrt(r2) / rmax * nbin)
                            cnt[i, m] += 1
                            l2[i, m] += 1.5 * dz * dz / r2 - 0.5
                        j = nxt[j]
        for m in range(nbin):
            v = 4 / 3 * np.pi * R[i] ** 3 * (((m + 1) * xmax / nbin) ** 3 - (m * xmax / nbin) ** 3) * dens
            cnt[i, m] = cnt[i, m] / v - 1
            l2[i, m] = 5 * l2[i, m] / v
    return cnt, l2


def st(x, ax):
    y = np.roll(x, 2 - ax, axis=1).copy()
    y = y[y[:, 2] < L / S]
    y[:, 2] *= S
    return y


def run(f, N=1000, lo=0.3, hi=2.0, rmin=None, rmaxcut=60.0):
    rng = np.random.default_rng(0)
    CC = []
    QQ = []
    BB = []
    CI = []
    QI = []
    BI = []
    for ib, (p, ax) in enumerate([(p, ax) for p in ('S1', 'S2') for ax in (0, 1, 2)]):
        A = cat(f, p + 'g1r')
        B = cat(f, f'{p}g1a{ax}')
        if A is None or B is None:
            continue
        if (p, ax) not in GS:
            GS[p, ax] = Gal(st(gal(p, 'g1')[:, :3] % L, ax))
        g = GS[p, ax]
        A = A[A[:, 3] < rmaxcut][:N]
        a = A.copy()
        a[:, :3] = np.roll(A[:, :3], 2 - ax, axis=1)
        a = a[a[:, 2] < L / S]
        a[:, 2] *= S
        a[:, 3] *= S ** (1 / 3)
        b = B[B[:, 3] < rmaxcut * 1.02]
        z = lambda q: (q[:, 2] > XM * q[:, 3]) & (q[:, 2] < L - XM * q[:, 3])
        b = b[:N]
        b = b[z(b)]
        a = a[z(a)]
        c, q = pairsR(b[:, :3], b[:, 3], g.x, L, g.h, g.n, g.ng, XM, NX, g.nb)
        CC.append(c)
        QQ.append(q)
        BB.append(
            ib * 1000
            + (b[:, 0] // 256).astype(int) * 16
            + (b[:, 1] // 256).astype(int) * 4
            + (b[:, 2] // 256).astype(int)
        )
        c, q = pairsR(a[:, :3], a[:, 3], g.x, L, g.h, g.n, g.ng, XM, NX, g.nb)
        CI.append(c)
        QI.append(q)
        BI.append(
            ib * 1000
            + (a[:, 0] // 256).astype(int) * 16
            + (a[:, 1] // 256).astype(int) * 4
            + (a[:, 2] // 256).astype(int)
        )
    if not CC:
        return
    m = (xm > lo) & (xm < hi)

    def fit(C, Q, B):
        C, Q, B = map(np.concatenate, (C, Q, B))
        ub = np.unique(B)
        n = np.array([(B == u).sum() for u in ub])
        c = np.array([C[B == u].sum(0) for u in ub])
        q = np.array([Q[B == u].sum(0) for u in ub])
        w = 1 / np.maximum(((q - n[:, None] * (q.sum(0) / n.sum())) ** 2).sum(0) / n.sum() ** 2, 1e-12)
        tem = lambda c0: -2 / 3 * eps * np.gradient(c0, np.log(xm))

        def A(i):
            T = tem(c[i].sum(0) / n[i].sum())
            return (w * (q[i].sum(0) / n[i].sum()) * T)[m].sum() / (w * T * T)[m].sum()

        return (
            A(np.arange(len(ub))),
            np.std([A(rng.integers(0, len(ub), len(ub))) for _ in range(200)]),
            C.mean(0),
            Q.mean(0),
            len(B),
        )

    a, s, c, q, k = fit(CC, QQ, BB)
    ai, si, ci, qi, _ = fit(CI, QI, BI)
    print(
        f'{f:8s} N={N} used={k} nbox={len(CC)} A={a:.2f}+-{s:.2f} S/N={a/s:.1f} | ideal {ai:.2f}+-{si:.2f} S/N={ai/si:.1f}',
        flush=True,
    )
    return dict(c=c, q=q, ci=ci, qi=qi)


GS = {}
if __name__ == '__main__':
    for f in sys.argv[1:] or ['vide', 'videC', 'voxel', 'voxelB', 'swater', 'exodus', 'versus']:
        for N in (1000, 2000):
            r = run(f, N)
