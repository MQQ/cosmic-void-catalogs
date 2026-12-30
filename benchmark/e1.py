from root import *
from met import *
import fnd
from fnd import cic, ksm, _ws, swater

X = {k: gal(*k.split('_'))[:, :3] % L for k in ['S1_g1', 'S1_g2', 'S1_g3', 'S2_g1', 'S2_g2']}
n = 160
mps = L / 536154 ** (1 / 3)


def field(x, kind, s):
    d = cic(x, L, n) * n**3 / len(x) - 1
    if kind == 'gauss':
        return ksm(d, L, s)
    if kind == 'top':
        return ksm(d, L, s, 'tophat')


F20 = at(dm('S1', 20), np.random.default_rng(1).random((100000, 3)) * L)
F20s = np.sort(F20)


def ev(kind, s, rank):
    r = {}
    for k, x in X.items():
        a = swater(x, L, delta=field(x, kind, s))  # c,Rcore,dmin,Rext
        key = -a[:, 3] if rank == 'R' else a[:, 4] if rank == 'd' else a[:, 4] * a[:, 3] ** 1.2
        r[k] = a[np.argsort(key, kind='stable')]
    m = lambda a, b: match(r[a][:1000], r[b][:2000], 15.0).mean()
    rep = np.mean([m('S1_g1', 'S1_g2'), m('S1_g1', 'S1_g3'), m('S1_g2', 'S1_g3'), m('S2_g1', 'S2_g2')])
    d = np.mean([at(dm(k[:2], 20), r[k][:1000]).mean() for k in X])
    d30 = np.mean([at(dm(k[:2], 30), r[k][:1000]).mean() for k in X])
    print(
        f'{kind:6s} {s/mps:4.2f}mps={s:5.1f} rank={rank:3s} N={len(r["S1_g1"]):6d} rep={rep:.3f} dm20={d:.3f} dm30={d30:.3f}',
        flush=True,
    )


for s in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
    for rank in ('R', 'd', 'Rd'):
        ev('gauss', s * mps, rank)
for s in (15.0, 20.0, 25.0, 30.0):
    for rank in ('d',):
        ev('top', s, rank)
