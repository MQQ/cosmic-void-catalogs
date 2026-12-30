"""Does the ranking of finders hold at other galaxy densities? two independent samples per box, real space. Also bias 1.4 sample."""

from root import *
from met import *
import fnd
import time

rng = np.random.default_rng(11)
rn = rng.random((200000, 3)) * L
g = lambda p, k: gal(p, k)[:, :3] % L


def pair(n):
    if n == 1e-4:
        a, b = g('S1', 'g1'), g('S1', 'g2')
        return a[rng.random(len(a)) < 0.2], b[rng.random(len(b)) < 0.2]
    if n == 1e-3:
        return np.concatenate([g('S1', 'g1'), g('S1', 'g2')]), np.concatenate([g('S1', 'g3'), g('S1', 'g4')])
    if n == 2e-3:
        return np.concatenate([g('S1', f'g{i}') for i in (1, 2, 3, 4)]), np.concatenate(
            [g('S1', f'g{i}') for i in (5, 6, 7, 8)]
        )


N = {1e-4: 300, 1e-3: 1000, 2e-3: 1000}
for n in [float(q) for q in sys.argv[1].split(',')]:
    A, B = pair(n)
    mps = n ** (-1 / 3)
    d = max(15.0, 0.8 * mps)
    RT = 20 if n > 2e-4 else 30
    t0 = at(dm('S1', RT), rn)
    thr = np.quantile(t0, 0.10)
    for f in sys.argv[2].split(','):
        t = time.time()
        r = []
        for q, x in enumerate((A, B)):
            fn = f'res/ladder_{f}_{n:.0e}_{q}.npy'
            if os.path.exists(fn):
                a = np.load(fn)
            else:
                if f == 'vide':
                    a = fnd.vide(x, L, full=True, tag='lad')
                elif f in ('versus',):
                    a = fnd.versus(x, L)
                elif f == 'exodus':
                    a = fnd.exodus(x, L, rmin=max(12.0, 1.2 * mps), rmax=90.0)
                elif f == 'voxel':
                    a = fnd.voxel(x, L, tag='lad')
                else:
                    a = fnd.swater(x, L)
                np.save(fn, a)
            r.append(a)
        for nm, c0 in ((f, 0),) + ((('videC', 6),) if f == 'vide' else ()):
            u = [np.c_[a[:, c0 : c0 + 3] % L, a[:, 3]][np.argsort(-a[:, 3])] for a in r]
            k = min(N[n], len(u[0]) // 2)
            m = match(u[0][:k], u[1][: 2 * k], d).mean()
            c = 1 - np.exp(-2 * k * 4 / 3 * np.pi * d**3 / L**3)
            tr = at(dm('S1', RT), u[0][:k])
            print(
                f'n={n:.0e} {nm:7s} N={len(u[0]):6d} top{k} R>{u[0][k-1,3]:.0f} match<{d:.0f}: {m:.2f} (chance {c:.2f}) corrected {(m-c)/(1-c):.2f} | matter in {RT}: {tr.mean():.3f} truly empty {np.mean(tr<thr):.2f} | {time.time()-t:.0f}s',
                flush=True,
            )
