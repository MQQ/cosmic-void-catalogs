import numpy as np
import sys


def pk(d, L, nb=20):
    N = d.shape[0]
    f = np.fft.rfftn(d) * (L / N) ** 1.5 / N**0 * 1.0
    k = np.fft.fftfreq(N, L / N) * 2 * np.pi
    kz = np.fft.rfftfreq(N, L / N) * 2 * np.pi
    K = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    P = np.abs(f) ** 2 / N**3 * 1.0 * (L / N) ** 0
    w = np.ones_like(K)
    w[:, :, 1 : -1 if N % 2 == 0 else None] = 2
    b = np.linspace(2 * np.pi / L * 0.5, np.pi * N / L, nb + 1)
    i = np.digitize(K.ravel(), b)
    s = np.bincount(i, (w * P).ravel(), nb + 2)[1:-1]
    n = np.bincount(i, w.ravel(), nb + 2)[1:-1]
    kk = np.bincount(i, (w * K).ravel(), nb + 2)[1:-1]
    return kk / n, s / n


if __name__ == '__main__':
    N, L = 128, 512.0
    r = np.fromfile('t128_rho.f32', 'f4').reshape(N, N, N)
    print(r.mean(), r.min(), r.max())
    k, p = pk(r / r.mean() - 1, L)
    print(np.c_[k, p][:8])
