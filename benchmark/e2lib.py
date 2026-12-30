from met import *
from fnd import cic, ksm, _ws, swater

n = 160
import scipy.fft as sf

n = 160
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
