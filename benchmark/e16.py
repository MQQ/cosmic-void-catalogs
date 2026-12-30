"""HEADROOM: can a trained nonlinear map from galaxies to matter beat plain smoothing? Train on S2 (other universe), test on S1."""

from root import *
from met import *
from fnd import cic, ksm, swater
import scipy.fft as sf
from scipy.ndimage import map_coordinates
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

n = 128
RR = (8, 11, 14, 17, 20, 24, 28, 33, 40, 50, 65)
k = np.fft.fftfreq(n, L / n) * 2 * np.pi
kz = np.fft.rfftfreq(n, L / n) * 2 * np.pi
kk = [k[:, None, None], k[None, :, None], kz[None, None, :]]
K2 = kk[0] ** 2 + kk[1] ** 2 + kk[2] ** 2
K = np.sqrt(K2)
K2[0, 0, 0] = 1


def feats(x):
    d = cic(x % L, L, n) * n**3 / len(x) - 1
    D = sf.rfftn(d, workers=2)
    o = []
    for R in RR:
        q = K * R
        q[0, 0, 0] = 1
        W = 3 * (np.sin(q) - q * np.cos(q)) / q**3
        W[0, 0, 0] = 1
        o.append(sf.irfftn(D * W, s=(n,) * 3, workers=2).astype('f4'))
    for s in (10.0, 18.0, 30.0):  # tidal field eigenvalues of the smoothed galaxy field
        G = D * np.exp(-0.5 * K2 * s * s) / K2
        T_ = np.empty((n**3, 3, 3), 'f4')
        for a in range(3):
            for b in range(a, 3):
                T_[:, a, b] = T_[:, b, a] = sf.irfftn(G * kk[a] * kk[b], s=(n,) * 3, workers=2).ravel()
        e = np.linalg.eigvalsh(T_)
        o += [e[:, q].reshape(n, n, n) for q in range(3)]
    return np.stack([q.ravel() for q in o], 1)


def truth(p):
    f = dm(p, 20)
    return (
        0.125
        * sum(
            np.roll(f, (0,) * 3, (0, 1, 2))[a::2, b::2, c::2] for a in (0, 1) for b in (0, 1) for c in (0, 1)
        ).ravel()
    )


t = __import__('time').time()
F2 = feats(gal('S2', 'g1')[:, :3])
y2 = truth('S2')
rng = np.random.default_rng(0)
i = rng.choice(n**3, 350000, replace=False)
m = HGB(max_iter=350, learning_rate=0.06, max_leaf_nodes=48, min_samples_leaf=150, l2_regularization=1.0).fit(
    F2[i], y2[i]
)
print('train %.0fs' % (__import__('time').time() - t), flush=True)
y1 = truth('S1')
P = {}
for g in ('g1', 'g2'):
    F1 = feats(gal('S1', g)[:, :3])
    P[g] = m.predict(F1)
    j = RR.index(20)
    A = np.c_[np.ones(len(F2)), F2[:, : len(RR)]]
    be = np.linalg.lstsq(A[i], y2[i], rcond=None)[0]
    lin = np.c_[np.ones(len(F1)), F1[:, : len(RR)]] @ be
    P[g + 'lin'] = lin
    print(
        g,
        'corr with true 20 Mpc/h matter: plain count %.4f, best linear mix %.4f, trained %.4f'
        % (np.corrcoef(F1[:, j], y1)[0, 1], np.corrcoef(lin, y1)[0, 1], np.corrcoef(P[g], y1)[0, 1]),
        flush=True,
    )
    P[g + 'pl'] = F1[:, j]
    P[g + 't28'] = F1[:, RR.index(28)]
tru = np.load('w/true20_S1.npy')
for nm in ('pl', 't28', 'lin', ''):
    v = {}
    for g in ('g1', 'g2'):
        a = swater(np.zeros((536154, 3)), L, delta=P[g + nm].reshape(n, n, n).astype('f8') - (0.0))
        v[g] = a[np.argsort(a[:, 4], kind='stable')]
    b = v['g1'][:1000]
    print(
        f'{nm or "trained":8s} minima {len(v["g1"])} | deepest 1000 true voids recovered {match(tru[:1000],b,15.).mean():.2f} | found ones among 2000 deepest true {match(b,tru[:2000],15.).mean():.2f} | repeat {match(b,v["g2"][:2000],15.).mean():.2f} | matter at centres {at(dm("S1",20),b).mean():.3f}',
        flush=True,
    )
