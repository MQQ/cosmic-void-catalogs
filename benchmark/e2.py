from root import *
from met import *
from fnd import cic, ksm, _ws, swater
import scipy.fft as sf

X = {k: gal(*k.split('_'))[:, :3] % L for k in ['S1_g1', 'S1_g2', 'S1_g3', 'S2_g1', 'S2_g2']}
n = 160
mps = L / 536154 ** (1 / 3)
k = np.fft.fftfreq(n, L / n) * 2 * np.pi
kz = np.fft.rfftfreq(n, L / n) * 2 * np.pi
K = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz**2)


def pkbin(dk):
    w = np.ones(K.shape)
    w[:, :, 1:-1] = 2
    b = np.minimum((K / (2 * np.pi / L)).astype(int), 200)
    return (
        np.bincount(b.ravel(), (np.abs(dk) ** 2 * w).ravel(), 201)
        / np.maximum(np.bincount(b.ravel(), w.ravel(), 201), 1)
        * L**3
        / n**6,
        b,
    )


def cicw():
    s = lambda q: np.sinc(q * L / n / 2 / np.pi) ** 2
    return s(k)[:, None, None] * s(k)[None, :, None] * s(kz)[None, None, :]


Wc = cicw()


def wf(x, top=None, mode='wf', lt=None):
    d = cic(x, L, n) * n**3 / len(x) - 1
    dk = sf.rfftn(d, workers=2) / Wc
    P, b = pkbin(dk * Wc)
    shot = 1 / (len(x) / L**3)
    # shot noise after CIC ~ shot*<W^2>; use deconvolved power with direct shot
    P2, b = pkbin(dk)
    S = np.maximum(P2 - shot, 0)
    import scipy.ndimage as nd

    S = nd.gaussian_filter1d(S, 2)
    F = (S / (S + shot))[b]
    if mode == 'wf':
        dk = dk * F
    if top:
        q = K * top
        q[0, 0, 0] = 1
        W = 3 * (np.sin(q) - q * np.cos(q)) / q**3
        W[0, 0, 0] = 1
        dk = dk * W
    return sf.irfftn(dk, s=(n,) * 3, workers=2), F


def ev(name, mk):
    r = {}
    for kk, x in X.items():
        a = swater(x, L, delta=mk(x))
        r[kk] = a[np.argsort(a[:, 4], kind='stable')]
    m = lambda a, b: match(r[a][:1000], r[b][:2000], 15.0).mean()
    rep = np.mean([m('S1_g1', 'S1_g2'), m('S1_g1', 'S1_g3'), m('S1_g2', 'S1_g3'), m('S2_g1', 'S2_g2')])
    d = [np.mean([at(dm(kk[:2], q), r[kk][:1000]).mean() for kk in X]) for q in (15, 20, 30)]
    print(
        f'{name:14s} N={len(r["S1_g1"]):6d} rep={rep:.3f} dm15={d[0]:.3f} dm20={d[1]:.3f} dm30={d[2]:.3f}',
        flush=True,
    )


F = wf(X['S1_g1'])[1]
for kk in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6):
    s = np.abs(K - kk) < 0.01
    print('k', kk, 'WF', F[s].mean().round(3))
for t in (None, 10, 15, 20, 25, 30):
    ev(f'WF top{t}', lambda x: wf(x, t)[0])
for t in (15, 20, 25, 30):
    ev(f'plain top{t}', lambda x: wf(x, t, 'plain')[0])
