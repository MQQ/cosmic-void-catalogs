"""Gaussian-field prediction of the AP response of a finder that smooths in the assumed (fiducial) coordinates.
found centres:  xi2(r) = -(2/3)eps Int k^2dk/2pi^2 (dP/dlnk) W j2(kr)      (shot noise is isotropic in any coordinates -> no response)
ideal centres:  xi2(r) = -(2/3)eps Int k^2dk/2pi^2 d[(P+N)W]/dlnk j2(kr)"""

import numpy as np
from scipy.special import spherical_jn as j


def T(k, om=0.3111, ob=0.049, h=0.6766, ns=0.9665):  # BBKS+Sugiyama is enough here
    G = om * h * np.exp(-ob * (1 + np.sqrt(2 * h) / om))
    q = k / G
    return (
        np.log(1 + 2.34 * q)
        / (2.34 * q)
        * (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4) ** -0.25
    )


k = np.logspace(-4, 1, 6000)
P = k**0.9665 * T(k) ** 2
x = k * 8
w8 = 3 * (np.sin(x) - x * np.cos(x)) / x**3
P *= (0.81 * 0.77) ** 2 / np.trapz(k**3 * P * w8**2 / 2 / np.pi**2, np.log(k))
lk = np.log(k)


def resp(n, win, b=2.0, lo=15, hi=80, cross=False, bk=0.0, same=True, pr=False):
    Pg = b * b * P
    N = 0 if not same else 1 / n
    W = win(k) * (1 + bk * k * k)
    r = np.arange(2.5, 100, 5.0)
    c = np.exp(-((k * 0.8) ** 2))  # tiny damping for numerics
    I = lambda F, l: np.array([np.trapz(k**3 * F * c * j(l, k * q), lk) for q in r]) / 2 / np.pi**2
    dP = np.gradient(Pg, lk)
    f = I(dP * W, 2)
    d = I(np.gradient((Pg + N) * W, lk), 2)
    m = (r > lo) & (r < hi)
    # shell errors: pair noise ~ 1/r (counts per shell ~ r^2 dr) plus floor
    w = (r**2 / (1 + (r / 40) ** 2))[m]
    A = (w * f[m] * d[m]).sum() / (w * d[m] ** 2).sum()
    S = np.sqrt((w * f[m] ** 2).sum() / (w * d[m] ** 2).sum())
    return A, S, r, f, d


G = lambda s: (lambda k: np.exp(-0.5 * (k * s) ** 2))


def TH(R):
    def f(k):
        x = k * R
        return 3 * (np.sin(x) - x * np.cos(x)) / x**3

    return f


if __name__ == '__main__':
    for n in (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 1e-1):
        mps = n ** (-1 / 3)
        print(f'n={n:.1e} mps={mps:.1f}', end=' ')
        for nm, w in (
            (f'gauss 1mps', G(mps)),
            ('gauss 12.6', G(12.6)),
            ('gauss 8', G(8.0)),
            ('tophat25', TH(25.0)),
        ):
            print(f'| {nm}: same {resp(n,w)[0]:.2f} other-galaxies {resp(n,w,same=False)[0]:.2f}', end=' ')
        print()
