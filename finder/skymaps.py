"""What the matter of an AbacusSummit simulation does to the CMB, as seen by the observer of its galaxy mock: the lensing convergence, and the change of temperature by decaying potentials (ISW).

    python skymaps.py 0-9 /data      -> /data/skymaps/ph000.npz: kappa and isw (in microkelvin), HEALPix maps with nside 512
    python skymaps.py slices 0-9 /data   -> /data/skymaps/slice000.npz: the same from the matter in and near one sample only (150 Mpc/h on both sides), kappa_BGS and so on. What the voids of the sample do to the CMB stands out better there
    python skymaps.py observer 21 /data  -> /data/skymaps/c000_021.npz: all of it for an observer of our own surveys, phase 2, observer 1 (universes.frame)
    python skymaps.py check /data    the power of these maps against linear theory

Each pixel sums the simulation along its line of sight from 30 Mpc/h to the distance of z = 1.15, in steps of 5 Mpc/h. The simulation output is the one that the mock's galaxies come from (truth.output): z = 0.2 up to z = 0.4,
0.5 up to 0.6, 0.8 beyond, corrected with the linear growth to the redshift of each step. The matter beyond is left out: it adds noise, but no signal around our voids.
ISW: 2/c^3 times the change of the potential along the way, with the linear rate f - 1."""

import os
import sys
import numpy as np
import numba as nb
import healpy as hp
import scipy.fft as sf
import surveys
import voids
from surveys import OM, dist, redshift
from scipy.integrate import quad, trapezoid

BOX, NS, STEP, FAR = 2000.0, 512, 5.0, 1.15
LAST = 9345.0  # comoving distance of the CMB, Mpc/h
E = lambda z: np.sqrt(OM * (1 + z) ** 3 + 1 - OM)


def growth(z):
    return np.array([E(q) * quad(lambda x: (1 + x) / E(x) ** 3, q, np.inf)[0] for q in np.atleast_1d(z)])


def rate(z):
    return (OM * (1 + np.asarray(z)) ** 3 / E(z) ** 2) ** 0.55


def output(z):
    return np.where(z < 0.4, 0, np.where(z < 0.6, 1, 2))


OUT = (('0.200_fine', 0.2), ('0.500', 0.5), ('0.800', 0.8))


@nb.njit(cache=True, parallel=True, fastmath=True)
def _along(f, v, d, w, m, o):
    """adds to m: for every direction v the sum over the distances d of w times f, linear between cells. o: where the observer stands in the box"""
    N = f.shape[0]
    h = 2000.0 / N
    for i in nb.prange(len(v)):
        s = 0.0
        for j in range(len(d)):
            x = ((v[i, 0] * d[j] + o[0]) / h - 0.5) % N
            y = ((v[i, 1] * d[j] + o[1]) / h - 0.5) % N
            z = ((v[i, 2] * d[j] + o[2]) / h - 0.5) % N
            a = int(x)
            b = int(y)
            c = int(z)
            x -= a
            y -= b
            z -= c
            a %= N
            b %= N
            c %= N
            A = (a + 1) % N
            B = (b + 1) % N
            C = (c + 1) % N
            s += w[j] * (
                (1 - x)
                * (
                    (1 - y) * ((1 - z) * f[a, b, c] + z * f[a, b, C])
                    + y * ((1 - z) * f[a, B, c] + z * f[a, B, C])
                )
                + x
                * (
                    (1 - y) * ((1 - z) * f[A, b, c] + z * f[A, b, C])
                    + y * ((1 - z) * f[A, B, c] + z * f[A, B, C])
                )
            )
        m[i] += s


def coarse(d, n=400):
    k = len(d) // n
    return d.reshape(n, k, n, k, n, k).mean((1, 3, 5)) if k > 1 else d


def potential(d):
    """delta / k^2, in (Mpc/h)^2"""
    N = len(d)
    k = 2 * np.pi * np.fft.fftfreq(N, BOX / N)
    q = (
        k[:, None, None] ** 2
        + k[None, :, None] ** 2
        + (2 * np.pi * np.fft.rfftfreq(N, BOX / N))[None, None, :] ** 2
    ).astype('f4')
    q[0, 0, 0] = np.inf
    return sf.irfftn(sf.rfftn(d, workers=voids.NT) / q, s=d.shape, workers=voids.NT).astype('f4')


def maps(folder, i, edges=(), frame=None):
    """kappa and isw of the shells between these distances (none: one shell, all of it): two arrays (shell, pixel). frame: how the observer is turned and shifted in the box, if it is not that of DESI's mocks (universes.py)"""
    v = np.stack(hp.pix2vec(NS, np.arange(12 * NS**2)), 1)
    v, at = (v, np.full(3, 1000.0)) if frame is None else (v @ frame[0], -np.asarray(frame[1]))
    d = np.arange(30 + STEP / 2, dist(FAR), STEP)
    z = redshift(d)
    o = output(z)
    D = growth(z)
    s = np.searchsorted(edges, d)
    c = 2997.92458
    k, t = np.zeros((2, len(edges) + 1, len(v)))
    for n, (name, z0) in enumerate(OUT):
        f = coarse(np.load(folder + '/matter/ph%03d_z%s.npz' % (i, name))['delta'].astype('f4'))
        p = potential(f)
        for a in np.unique(s[o == n]):
            j = (o == n) & (s == a)
            g = D[j] / growth(z0)
            _along(f, v, d[j], 1.5 * OM / c**2 * d[j] * (1 - d[j] / LAST) * (1 + z[j]) * g * STEP, k[a], at)
            _along(
                p, v, d[j], 2 * 1.5 * OM / c**3 * E(z[j]) * (1 - rate(z[j])) * g * STEP * 2.7255e6, t[a], at
            )  # phi = -3/2 Om (1 + z) delta / k^2 / c^2 (here without the sign), its rate of change per distance H (f - 1) / (1 + z)
    return k, t


def slices(folder, i, near=150.0, frame=None, only=None):
    ends = {
        n: (dist(a) - near, dist(b) + near)
        for n, (_, a, b) in surveys.SLICES.items()
        if n != 'FAINT' and n in (only or [n])
    }
    edges = np.unique(np.concatenate(list(ends.values())))
    k, t = maps(folder, i, edges, frame)
    mid = (np.r_[-np.inf, edges] + np.r_[edges, np.inf]) / 2
    out = {}
    for n, (a, b) in ends.items():
        j = np.isfinite(mid) & (mid > a) & (mid < b)
        out['kappa_' + n], out['isw_' + n] = k[j].sum(0).astype('f4'), t[j].sum(0).astype('f4')
    if frame is not None:
        return out | {'kappa': k.sum(0).astype('f4'), 'isw': t.sum(0).astype('f4')}
    np.savez(folder + '/skymaps/slice%03d.npz' % i, **out)


def observer(folder, i):
    """both kinds of maps for an observer of universes.py"""
    import universes

    f = folder + '/skymaps/c000_%03d.npz' % i
    np.savez(f + '.tmp.npz', **slices(folder, i // 10, frame=universes.frame(*divmod(i, 10))))
    os.rename(f + '.tmp.npz', f)


def linear(k, h=0.6736, ob=0.0493, ns=0.9649, s8=0.8080):
    """the linear power spectrum of the matter today, (Mpc/h)^3, for AbacusSummit's cosmology: the fit of Eisenstein and Hu (1998) without wiggles, good to a few percent"""

    def shape(k):
        om, b = OM * h * h, ob / OM
        s = 44.5 * np.log(9.83 / om) / np.sqrt(1 + 10 * (ob * h * h) ** 0.75) * h
        a = 1 - 0.328 * np.log(431 * om) * b + 0.38 * np.log(22.3 * om) * b * b
        g = OM * h * (a + (1 - a) / (1 + (0.43 * k * s) ** 4))
        q = k * 1.0104 / g
        L = np.log(2 * np.e + 1.8 * q)
        return k**ns * (L / (L + (14.2 + 731 / (1 + 62.5 * q)) * q * q)) ** 2

    q = np.geomspace(1e-4, 20, 4000)
    x = 8 * q
    w = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    return shape(k) * s8**2 / trapezoid(q**3 * shape(q) * w * w / 2 / np.pi**2, np.log(q))


def check(folder):
    """each multipole sees the matter at k = l / distance"""
    import glob

    F = sorted(glob.glob(folder + '/skymaps/ph*.npz'))
    d = np.arange(30 + STEP / 2, dist(FAR), STEP)
    z = redshift(d)
    g = growth(z) / growth(0)
    l = np.arange(2, 301)
    P = linear((l[:, None] + 0.5) / d[None])
    c = 2997.92458
    k = (l[:, None] + 0.5) / d[None]
    T = {
        'kappa': (P * (1.5 * OM / c**2 * d * (1 - d / LAST) * (1 + z) * g) ** 2 / d**2 * STEP).sum(1),
        'isw': (P * (3 * OM / c**3 * E(z) * (1 - rate(z)) * g * 2.7255e6 / k**2) ** 2 / d**2 * STEP).sum(1),
    }
    for m in T:
        C = np.array(
            [
                hp.anafast(np.load(f)[m].astype('f8'), lmax=300)[2:] / hp.pixwin(NS, lmax=300)[2:] ** 2
                for f in F
            ]
        )
        w = 2 * l + 1
        for a, b in ((2, 10), (10, 20), (20, 40), (40, 70), (70, 100), (100, 150), (150, 300)):
            j = (l >= a) & (l < b)
            r = (C[:, j] * w[j]).sum(1) / (T[m][j] * w[j]).sum()
            print(
                '%-5s multipoles %3d to %3d: power over linear theory %.3f ± %.3f (scatter of one simulation %.3f)'
                % (m, a, b, r.mean(), r.std(ddof=1) / len(r) ** 0.5, r.std(ddof=1))
            )


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check(sys.argv[2])
        sys.exit()
    if sys.argv[1] == 'observer':
        observer(sys.argv[3], int(sys.argv[2]))
        sys.exit()
    a, b = map(int, sys.argv[-2].split('-'))
    folder = sys.argv[-1]
    os.makedirs(folder + '/skymaps', exist_ok=True)
    for i in range(a, b + 1):
        f = folder + '/skymaps/%s%03d.npz' % ('slice' if sys.argv[1] == 'slices' else 'ph', i)
        if os.path.exists(f):
            continue
        if sys.argv[1] == 'slices':
            slices(folder, i)
            print(i, 'done', flush=True)
            continue
        k, t = (q[0].astype('f4') for q in maps(folder, i))
        np.savez(f, kappa=k, isw=t)
        print(i, 'kappa %.4f, isw %.2f microkelvin (scatter)' % (k.std(), t.std()), flush=True)
