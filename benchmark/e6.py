"""What tells a real void from a noise void? Truth = true matter contrast in a 20 Mpc/h sphere at the centre, in the emptiest 10% of space.
Score calibrated on S2 (other simulation), tested on S1."""

from root import *
from met import *
from fnd import cic, ksm, swater
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC, brier_score_loss

rng = np.random.default_rng(3)
n = 160
rnd = rng.random((200000, 3)) * L
thr = {p: np.quantile(at(dm(p, 20), rnd), 0.10) for p in ('S1', 'S2')}
print('emptiest 10% threshold', thr)
X = {k: gal(*k.split('_'))[:, :3] % L for k in ['S1_g1', 'S1_g2', 'S2_g1', 'S2_g2']}
F = {}


def maps(k):
    if k in F:
        return F[k]
    d = cic(X[k], L, n)
    d = d / d.mean() - 1
    F[k] = [
        ksm(d, L, 15, 'tophat'),
        ksm(d, L, 20, 'tophat'),
        ksm(d, L, 30, 'tophat'),
        ksm(d, L, 45, 'tophat'),
    ]
    return F[k]


def interp(f, c):
    from scipy.ndimage import map_coordinates

    return map_coordinates(f, (c[:, :3] % L / (L / f.shape[0]) - 0.5).T, order=1, mode='grid-wrap')


def feat(k, c):
    return np.stack([interp(f, c) for f in maps(k)], 1)


def boot(k, c, nb=30, d=15.0):
    p, g = k.split('_')
    x = X[k]
    cn = np.zeros(len(c))
    for b in range(nb):
        y = x[rng.integers(0, len(x), len(x))] + rng.normal(0, 0.05, (len(x), 3))
        a = swater(y, L)
        a = a[np.argsort(-a[:, 3])][:2000]
        cn += match(c, a, d)
    return cn / nb


def lab(k, c):
    p = k[:2]
    return at(dm(p, 20), c) < thr[p]


def get(f, k):
    base = {'videC': 'vide'}.get(f, f)
    p, g = k.split('_')
    a = ld(base, p + g + 'r')
    if a is None:
        return None, None
    c0 = 6 if f == 'videC' else 0
    return np.c_[a[:, c0 : c0 + 3] % L, a[:, 3]], a


own = {
    'vide': {'density contrast (ZOBOV-style)': lambda a: a[:, 4], 'core density': lambda a: -a[:, 5]},
    'videC': {'density contrast (ZOBOV-style)': lambda a: a[:, 4], 'core density': lambda a: -a[:, 5]},
    'voxel': {'delta_min': lambda a: -a[:, 4], 'avg dens': lambda a: -a[:, 8]},
    'swater': {'delta_min': lambda a: -a[:, 4]},
    'versus': {},
    'exodus': {},
}
for f in ('vide', 'videC', 'voxel', 'swater', 'versus', 'exodus'):
    c, a = get(f, 'S1_g1')
    c2, a2 = get(f, 'S2_g1')
    if c is None or c2 is None:
        continue
    y = lab('S1_g1', c)
    y2 = lab('S2_g1', c2)
    f1 = feat('S1_g1', c)
    f2 = feat('S2_g1', c2)
    s = f'{f:7s} N={len(c)} real={y.mean():.2f} (largest 1000: {y[np.argsort(-c[:,3])[:1000]].mean():.2f}) | AUC radius {AUC(y,c[:,3]):.2f}'
    for nm, fn in own[f].items():
        s += f', {nm} {AUC(y,fn(a)):.2f}'
    m = LogisticRegression(C=100).fit(np.c_[f2, np.log(c2[:, 3])], y2)
    p = m.predict_proba(np.c_[f1, np.log(c[:, 3])])[:, 1]
    s += f' | galaxy count in 20: {AUC(y,-f1[:,1]):.2f}, calibrated score {AUC(y,p):.2f}'
    print(s, flush=True)
    b = np.linspace(0, 1, 6)
    i = np.digitize(p, b[1:-1])
    print(
        '   reliability (score bin: mean score -> true share, n):',
        ' '.join(
            f'{p[i==q].mean():.2f}->{y[i==q].mean():.2f}({(i==q).sum()})' for q in range(5) if (i == q).any()
        ),
        'Brier %.3f vs base %.3f' % (brier_score_loss(y, p), y.mean() * (1 - y.mean())),
    )
    if f in ('vide', 'voxel'):
        bt = boot('S1_g1', c)
        bt2 = boot('S2_g1', c2)
        m2 = LogisticRegression(C=100).fit(np.c_[f2, np.log(c2[:, 3]), bt2], y2)
        print(
            '   bootstrap share (30 resamples) AUC %.2f; score + bootstrap %.2f'
            % (AUC(y, bt), AUC(y, m2.predict_proba(np.c_[f1, np.log(c[:, 3]), bt])[:, 1])),
            flush=True,
        )
        o = np.argsort(-p)[:1000]
        print('   best 1000 by score: real %.2f, dm20 %.3f' % (y[o].mean(), at(dm("S1", 20), c[o]).mean()))
