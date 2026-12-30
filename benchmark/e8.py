"""Does the truth score survive a wrong calibration? Train on sample T (S2 matter), test on S1 real/redshift space."""

from root import *
from met import *
from fnd import cic, ksm, swater, exodus
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC

rng = np.random.default_rng(3)
n = 160
rnd = rng.random((200000, 3)) * L
thr = {p: np.quantile(at(dm(p, 20), rnd), 0.10) for p in ('S1', 'S2')}


def maps(x):
    d = cic(x % L, L, n)
    d = d / d.mean() - 1
    return [ksm(d, L, q, 'tophat') for q in (15, 20, 30, 45)]


from scipy.ndimage import map_coordinates


def feat(x, c):
    m = maps(x)
    return np.stack(
        [map_coordinates(f, (c[:, :3] % L / (L / n) - 0.5).T, order=1, mode='grid-wrap') for f in m], 1
    )


def zs(p):
    x = p[:, :3].copy()
    x[:, 2] += p[:, 5]
    return x % L


sm = {
    'real b=2.0': gal('S2', 'g1')[:, :3] % L,
    'z-space b=2.0': zs(gal('S2', 'g1')),
    'z-space b=2.9': zs(gal('H2', 'g1')),
    'z-space b=1.4': zs(gal('Q2', 'g1')),
}


def mk(x):
    a = swater(x, L)
    return a


M = {}
for k, x in sm.items():
    c = mk(x)
    y = at(dm('S2', 20), c) < thr['S2']
    M[k] = LogisticRegression(C=100).fit(feat(x, c), y)


def rel(p, y):
    i = np.digitize(p, [0.2, 0.4, 0.6, 0.8])
    return ' '.join(f'{p[i==q].mean():.2f}->{y[i==q].mean():.2f}' for q in range(5) if (i == q).sum() > 20)


for t, (x) in {'S1 real': gal('S1', 'g1')[:, :3] % L, 'S1 z-space': zs(gal('S1', 'g1'))}.items():
    # redshift-space centre: truth is at the real-space position; allow mean LOS shift ~ small, use same coordinates
    for fn, cc in (
        ('swater', mk(x)),
        ('versus', ld('versus', 'S1g1' + ('r' if 'real' in t else 'z'))),
        ('voxel', ld('voxel', 'S1g1' + ('r' if 'real' in t else 'z'))),
        ('vide', ld('vide', 'S1g1' + ('r' if 'real' in t else 'z'))),
    ):
        if cc is None:
            continue
        y = at(dm('S1', 20), cc) < thr['S1']
        F = feat(x, cc)
        print(f'{t:11s} {fn:7s} true share {y.mean():.2f}')
        for k, m in M.items():
            p = m.predict_proba(F)[:, 1]
            print(
                f'     calibrated on {k:14s} AUC {AUC(y,p):.3f} predicted share {p.mean():.2f} | {rel(p,y)}',
                flush=True,
            )
