"""A) probability from the galaxies alone: Wiener posterior P(matter contrast in 20 Mpc/h < t | galaxies), needs only the galaxy bias.  C) does agreement between finders add anything?"""

from root import *
from met import *
from fnd import cic, ksm, swater
import scipy.fft as sf
from scipy.stats import norm
from scipy.ndimage import map_coordinates, gaussian_filter1d
from sklearn.metrics import roc_auc_score as AUC, brier_score_loss as BS
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(3)
n = 160
R = 20.0
rnd = rng.random((200000, 3)) * L
thr = {p: np.quantile(at(dm(p, 20), rnd), 0.10) for p in ('S1', 'S2')}
k = np.fft.fftfreq(n, L / n) * 2 * np.pi
kz = np.fft.rfftfreq(n, L / n) * 2 * np.pi
K = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz**2)
sW = lambda q: np.sinc(q * L / n / 2 / np.pi) ** 2
Wc = sW(k)[:, None, None] * sW(k)[None, :, None] * sW(kz)[None, None, :]
q = K * R
q[0, 0, 0] = 1
WT = 3 * (np.sin(q) - q * np.cos(q)) / q**3
WT[0, 0, 0] = 1
wt = np.full(K.shape, 2.0)
wt[:, :, 0] = 1
wt[:, :, -1] = 1


def post(x, b, boost=1.0):
    """returns posterior mean of matter tophat contrast (3D map) and its sigma. b = galaxy bias (effective)"""
    d = cic(x % L, L, n) * n**3 / len(x) - 1
    dk = sf.rfftn(d, workers=2) / Wc
    bi = np.minimum((K / (2 * np.pi / L)).astype(int), 200)
    P = (
        np.bincount(bi.ravel(), (np.abs(dk) ** 2 * wt).ravel(), 201)
        / np.maximum(np.bincount(bi.ravel(), wt.ravel(), 201), 1)
        * L**3
        / n**6
    )
    N = L**3 / len(x)
    S = np.maximum(P - N, 0)
    S = gaussian_filter1d(S, 1.5)
    F = (S / (S + N))[bi]
    mu = sf.irfftn(dk * F * WT / b, s=(n,) * 3, workers=2)
    var = (S[bi] * (1 - F) / b**2 * WT**2 * wt)[K < np.pi * n / L].sum() / L**3
    return mu, np.sqrt(var)


ip = lambda f, c: map_coordinates(f, (c[:, :3] % L / (L / n) - 0.5).T, order=1, mode='grid-wrap')
x = gal('S1', 'g1')[:, :3] % L
zz = gal('S1', 'g1')
z = zz[:, :3].copy()
z[:, 2] += zz[:, 5]
z %= L


def rel(p, y):
    i = np.digitize(p, [0.2, 0.4, 0.6, 0.8])
    return ' '.join(
        f'{p[i==q].mean():.2f}->{y[i==q].mean():.2f}({(i==q).sum()})' for q in range(5) if (i == q).sum() > 20
    )


for nm, xx, b, suf in (('real', x, 2.0, 'r'), ('zspace', z, 2.25, 'z')):
    mu, s = post(xx, b)
    t = thr['S1']
    print(
        nm,
        'posterior sigma %.3f, prior sigma of matter %.3f' % (s, dm('S1', 20).std()),
        'mean of map check vs truth corr',
        np.corrcoef(ip(mu, rnd[:50000]), at(dm('S1', 20), rnd[:50000]))[0, 1].round(3),
    )
    y = at(dm('S1', 20), rnd[:100000]) < t
    p = norm.cdf((t - ip(mu, rnd[:100000])) / s)
    print('  random points: reliability', rel(p, y), 'AUC %.3f' % AUC(y, p))
    # lognormal: ln(1+d) gaussian with matched mean/var
    m = ip(mu, rnd[:100000])
    for f in ('vide', 'voxel', 'swater', 'versus', 'exodus'):
        a = ld(f, 'S1g1' + suf)
        c0 = 6 if f == 'vide' else 0
        c = np.c_[a[:, c0 : c0 + 3] % L, a[:, 3]]
        y = at(dm('S1', 20), c) < t
        p = norm.cdf((t - ip(mu, c)) / s)
        # skewness correction: shifted lognormal posterior with same mean and sigma, floor -1
        mm = np.maximum(ip(mu, c), -0.95)
        sg = np.sqrt(np.log(1 + (s / (1 + mm)) ** 2))
        pl = norm.cdf((np.log(1 + t) - np.log(1 + mm) + sg**2 / 2) / sg)
        print(
            f'  {f:7s} real {y.mean():.2f} | gauss AUC {AUC(y,p):.3f} mean p {p.mean():.2f} {rel(p,y)} | lognormal mean p {pl.mean():.2f} {rel(pl,y)}',
            flush=True,
        )
# C) consensus
names = ['videC', 'voxel', 'swater', 'versus', 'exodus']
C = {}
for f in names:
    a = cat(f, 'S1g1r')
    C[f] = a[:2500]
print(
    '\nconsensus: share real (emptiest 10%) by number of the 4 other finders with a void within 10 Mpc/h; N=2500 largest per finder'
)
d = cic(x, L, n)
d = d / d.mean() - 1
cnt20 = ksm(d, L, 20, 'tophat')
for f in names:
    c = C[f]
    y = at(dm('S1', 20), c) < thr['S1']
    k_ = np.sum([match(c, C[g], 10.0) for g in names if g != f], 0)
    s20 = -ip(cnt20, c)
    m = LogisticRegression(C=100).fit(np.c_[s20, k_][::2], y[::2])
    print(
        f'{f:7s} real {y.mean():.2f} |',
        ' '.join(f'{q}:{y[k_==q].mean():.2f}({(k_==q).sum()})' for q in range(5) if (k_ == q).any()),
        '| AUC agree %.2f counts %.2f both %.2f'
        % (AUC(y, k_), AUC(y, s20), AUC(y[1::2], m.predict_proba(np.c_[s20, k_][1::2])[:, 1])),
    )
