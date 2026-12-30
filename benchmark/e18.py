"""More galaxies or a better algorithm? repeatability of the smoothed watershed vs density"""

from root import *
from met import *
import fnd

rng = np.random.default_rng(11)
g = lambda k: gal('S1', k)[:, :3] % L
t0 = at(dm('S1', 20), rng.random((200000, 3)) * L)
thr = np.quantile(t0, 0.1)
tru = np.load('w/true20_S1.npy')[:1000]


def pair(n):
    if n < 5e-4:
        a, b = g('g1'), g('g2')
        return a[rng.random(len(a)) < n / 5e-4], b[rng.random(len(b)) < n / 5e-4]
    k = int(round(n / 5e-4))
    return np.concatenate([g(f'g{i}') for i in range(1, k + 1)]), np.concatenate(
        [g(f'g{i}') for i in range(k + 1, 2 * k + 1)]
    )


for n in (1e-4, 2.5e-4, 5e-4, 1e-3, 2e-3):
    A, B = pair(n)
    u = []
    for x in (A, B):
        a = fnd.swater(x, L)
        u.append(a[np.argsort(-a[:, 3])])
    K = min(1000, len(u[0]) // 2)
    m = match(u[0][:K], u[1][: 2 * K], 15.0).mean()
    c = 1 - np.exp(-2 * K * 4 / 3 * np.pi * 15**3 / L**3)
    t = at(dm('S1', 20), u[0][:K])
    d = np.sort(u[0][:, 4])
    b = u[0][np.argsort(u[0][:, 4])][:1000]
    print(
        f'n={n:.1e} voids {len(u[0])} top{K}: found again {m:.2f} (chance {c:.2f}), truly empty {np.mean(t<thr):.2f}, matter {t.mean():.2f}; deepest 1000 true voids found by the deepest 1000: {match(tru,b,15.).mean():.2f}',
        flush=True,
    )
