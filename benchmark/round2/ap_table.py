"""AP and growth errors by finder. ap_table.py [short]
Data: monopole and quadrupole of centre-galaxy correlation, 0-120 Mpc/h (galaxy pairs from 24). Free: AP stretch, growth, dilation, amplitude.
Derivatives are cross-multiplied between different universes only, so that their noise adds no fake information. (The universes share a part of their random numbers, see ../README.md. It changes these errors by -4% +- 5% for the large voids, 0.2% +- 0.9% for the small ones.) Errors on the errors: leave one universe out.
"""

from ap_read import *
import glob
import sys

files = sorted(glob.glob(O + 'U*_?.npz'))
R = [Run(f) for f in files]
U = np.array([os.path.basename(f)[:4] for f in files])
n = len(R)
US = sorted(set(U))
print(n, 'runs from', len(US), 'universes')
T1, T2, AL = (1, 1), (1, 1, 1), (1, 1, 1, 1, 1)


def e(i):
    return tuple([0] * i + [1])


CASES = [('galaxy pairs', 'gal', [(1,)], None)]
NAMES = {
    'vide': 'VIDE',
    'videC': 'VIDE, emptiest point',
    'grid': 'REVOLVER grid',
    'gridB': 'REVOLVER grid, barycentre',
    'own': 'our watershed',
    'own0.6': 'ours, less smoothing',
    'own1.5': 'ours, more smoothing',
    'exodus': 'spheres (exodus)',
}
for k, nm in NAMES.items():
    CASES += [
        (nm, k, sel, lab)
        for sel, lab in (
            ([T1], 'top 1000'),
            ([T2], 'top 2000'),
            ([AL], 'all'),
            ([T1, e(2), (0, 0, 0, 1, 1)], '3 size bins'),
        )
    ]
CASES += [
    ('density split', 'split', [e(0)], 'emptiest fifth'),
    ('density split', 'split', [e(0), e(4)], 'emptiest + densest'),
    ('density split', 'split', [e(0), e(1), e(3), e(4)], 'all fifths'),
]
SMIN = float(os.environ.get('SMIN', 0))
GMIN = float(os.environ.get('GMIN', 24))
gcut = np.r_[s > GMIN, s > GMIN]
vcut = np.r_[s > SMIN, s > SMIN]


def data(k, mode, sels):
    """per run: base vector, jackknife vectors, 4 derivatives, textbook stretch derivative"""
    out = []
    for r in R:
        B, J, D, I = [], [], [], []
        for w in sels:
            b, j, C, d, di = vec(r, k, mode, w)
            c = gcut if k == 'gal' else vcut
            B.append(b[c])
            J.append(j[:, c])
            D.append(d[:, c])
            I.append(di[c] if di is not None else d[0][c])
        if len(sels) > 1:  # one free amplitude for each bin
            m = len(sels)
            q = D[0].shape[1]
            A = np.zeros((3 + m, m * q))
            for i, d in enumerate(D):
                A[:3, i * q : (i + 1) * q] = d[:3]
                A[3 + i, i * q : (i + 1) * q] = d[3]
            D = [A]
        out.append(
            (np.concatenate(J, 1), np.nan_to_num(D[0]), np.nan_to_num(np.concatenate(I)), np.concatenate(B))
        )
    keep = np.any([np.abs(x[1]).sum(1) > 0 for x in out], 0)
    out = [(x[0], x[1][keep], x[2], x[3]) for x in out]  # drop amplitudes of empty bins
    bad = ~np.all([np.isfinite(x[0]).all(0) & (x[0].std(0) > 0) for x in out], 0)
    return out, bad


def cov(X):
    return np.mean([63 / 64 * (x[0] - x[0].mean(0)).T @ (x[0] - x[0].mean(0)) for x in X], 0)


def inv(C, bad):  # bins without pairs carry no weight; 2% of the identity steadies the inverse
    g = ~bad
    d = np.sqrt(np.diag(C)[g])
    c = C[np.ix_(g, g)] / np.outer(d, d)
    c = 0.98 * c + 0.02 * np.eye(len(c))
    O_ = np.zeros_like(C)
    O_[np.ix_(g, g)] = np.linalg.inv(c) / np.outer(d, d)
    return O_


def byU(D, us):
    return [np.mean([D[i] for i in np.where(U == u)[0]], 0) for u in us]


def cross(A, Ci, B):
    S, Q = sum(A), sum(B)
    m = len(A)
    return (S @ Ci @ Q.T - sum(a @ Ci @ b.T for a, b in zip(A, B))) / (m * (m - 1))


def sig(F):
    try:
        V = np.linalg.inv(F)
        return np.array(
            [np.sqrt(V[0, 0]) if V[0, 0] > 0 else np.nan, np.sqrt(V[1, 1]) if V[1, 1] > 0 else np.nan]
        )
    except np.linalg.LinAlgError:
        return np.array([np.nan, np.nan])


def joint(a, b):
    (a, ba), (b, bb) = a, b
    out = []
    for x, y in zip(a, b):
        pa, pb = x[1].shape[0], y[1].shape[0]
        na, nb = x[1].shape[1], y[1].shape[1]
        A = np.zeros((3 + (pa - 3) + (pb - 3), na + nb))
        A[:3, :na] = x[1][:3]
        A[:3, na:] = y[1][:3]
        A[3:pa, :na] = x[1][3:]
        A[pa:, na:] = y[1][3:]
        out.append((np.concatenate([x[0], y[0]], 1), A, None, np.concatenate([x[3], y[3]])))
    return out, np.r_[ba, bb]


def err(Xb, tb=False, scatter=False):
    X, bad = Xb
    D = [x[1].copy() for x in X]
    if tb:
        for d, x in zip(D, X):
            d[0] = x[2]
    Ci = inv(cov(X), bad)
    DU = byU(D, US)
    f = lambda idx: sig(cross([DU[i] for i in idx], Ci, [DU[i] for i in idx]))
    m = len(US)
    s0 = f(range(m))
    J = np.array([f([i for i in range(m) if i != j]) for j in range(m)]) if m > 2 else np.full((3, 2), np.nan)
    se = np.sqrt((m - 1) / m * np.nansum((J - np.nanmean(J, 0)) ** 2, 0))
    sc = np.nan
    if scatter:
        Dm = np.mean(DU, 0)
        F = cross(DU, Ci, DU)
        K = np.linalg.solve(F, Dm @ Ci)
        P_ = np.array([K @ np.nan_to_num(x[3]) for x in X])
        sc = P_[:, 0].std(ddof=1)
    return s0, se, sc


def resp(Xb):
    X, bad = Xb
    Ci = inv(cov(X), bad)
    d, t = byU([x[1][:1] for x in X], US), byU([x[2][None] for x in X], US)
    return (cross(d, Ci, t) / cross(t, Ci, t)).item()


def growth_fixed(Xb):  # growth known, only stretch, size and amplitudes free
    X, bad = Xb
    Ci = inv(cov(X), bad)
    DU = byU([np.delete(x[1], 1, 0) for x in X], US)
    return sig(cross(DU, Ci, DU))[0]


if __name__ == '__main__':
    G = data('gal', 'z', [(1,)])
    g0, ge, gs = err(G, scatter=True)
    print(
        'per cent errors for one box of 1.07 (Gpc/h)^3 seen along one direction, on the stretch / on growth'
    )
    print(
        '%-48s stretch %5.2f (%.2f) scatter %.2f growth %5.1f, stretch if growth known %.2f'
        % (
            'galaxy pairs alone, %g-120 Mpc/h' % GMIN,
            100 * g0[0],
            100 * ge[0],
            100 * gs,
            100 * g0[1],
            100 * growth_fixed(G),
        )
    )
    if len(sys.argv) > 1:
        CASES = [
            c
            for c in CASES
            if c[3] in ('all', '3 size bins', 'all fifths', None)
            and c[1] in ('gal', 'vide', 'videC', 'grid', 'own', 'own0.6', 'exodus', 'split')
        ]
    for mode, ttl in (
        ('z', 'VOIDS FOUND IN REDSHIFT SPACE'),
        ('r', 'VOIDS FOUND IN REAL SPACE (perfect reconstruction), galaxies in redshift space'),
    ):
        if mode == 'r' and len(sys.argv) > 1:
            break
        print('\n' + ttl)
        for nm, k, sels, lab in CASES[1:]:
            if mode == 'r' and lab in ('top 1000', '3 size bins', 'emptiest + densest'):
                continue
            X = data(k, mode, sels)
            a, ae, sc = err(X, scatter=True)
            J = joint(G, X)
            jz, je, _ = err(J)
            t = '| kept %.2f, if all kept %.2f' % (resp(X), 100 * err(X, True)[0][0]) if mode == 'z' else ''
            print(
                '%-26s %-18s | stretch %5.2f (%.2f) scatter %5.2f growth %5.1f (%.1f) | growth known %.2f | with pairs: stretch %.2f (%.2f) growth %4.1f (%.1f) %s'
                % (
                    nm,
                    lab,
                    100 * a[0],
                    100 * ae[0],
                    100 * sc,
                    100 * a[1],
                    100 * ae[1],
                    100 * growth_fixed(X),
                    100 * jz[0],
                    100 * je[0],
                    100 * jz[1],
                    100 * je[1],
                    t,
                ),
                flush=True,
            )
