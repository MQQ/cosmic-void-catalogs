"""Prototype: smoothed-field void finder for surveys. Data + randoms (any mask, n(z), weights) -> void list with a calibrated chance of being truly empty.
1 smooth data and randoms with the same Gaussian, contrast = data/(alpha randoms)-1   2 watershed of that field   3 score = logistic fit on counts-to-expected in 15/20/30/45 Mpc/h spheres + expected number of galaxies
"""

from root import *
from met import *
from fnd import cic, ksm, _ws
from scipy.ndimage import map_coordinates

RS = (15.0, 20.0, 30.0, 45.0)


class Fld:
    """survey in a padded cube of side B, corner o"""

    def __init__(s, d, r, wd=None, wr=None, sig=12.6, cell=6.4, pad=80.0, cover=0.5):
        lo = r.min(0) - pad
        s.B = float((r.max(0) + pad - lo).max())
        s.n = int(np.ceil(s.B / cell))
        s.n += s.n % 2
        s.o = lo
        s.h = s.B / s.n
        s.al = len(d) / len(r)
        D = cic(d - lo, s.B, s.n)
        Rn = cic(r - lo, s.B, s.n) * s.al
        s.nbar = Rn / s.h**3
        s.D, s.Rn = D, Rn
        # coverage: share of the smoothing volume inside the survey, from a binary mask of cells with randoms
        occ = (ksm(Rn, s.B, s.h * 1.5) > 0.05 * np.median(Rn[Rn > 0])).astype(float)
        s.occ = occ
        g = lambda f: ksm(f, s.B, sig)
        s.cov = g(occ)
        den = g(Rn)
        ok = (s.cov > cover) & (occ > 0)
        s.f = np.where(ok, g(D) / np.maximum(den, 1e-9) - 1, 9.0)
        s.ok = ok
        s.cnt = [
            (ksm(D, s.B, q, 'tophat'), ksm(Rn, s.B, q, 'tophat'), ksm(occ, s.B, q, 'tophat')) for q in RS
        ]

    def at(s, f, c):
        return map_coordinates(f, ((c - s.o) / s.h - 0.5).T, order=1, mode='nearest')

    def voids(s):
        n = s.n
        f = s.f
        p = _ws(f)
        r, inv, ct = np.unique(p, return_inverse=True, return_counts=True)
        core = np.bincount(inv, ((f < 0) & s.ok).ravel().astype(float))
        i, j, k = r // (n * n), (r // n) % n, r % n
        c = np.stack([i, j, k], 1).astype(float)
        f0 = f[i, j, k]
        for a in range(3):
            o = [0, 0, 0]
            o[a] = 1
            fp = f[(i + o[0]) % n, (j + o[1]) % n, (k + o[2]) % n]
            fm = f[(i - o[0]) % n, (j - o[1]) % n, (k - o[2]) % n]
            w = np.where(
                (fp < 8) & (fm < 8),
                np.clip(0.5 * (fm - fp) / np.maximum(fm + fp - 2 * f0, 1e-9), -0.5, 0.5),
                0,
            )
            c[:, a] += w
        keep = (f0 < 0) & s.ok[i, j, k]
        c = (c + 0.5) * s.h + s.o
        return np.c_[c, (3 * core * s.h**3 / 4 / np.pi) ** (1 / 3), f0][keep]

    def feat(s, c):
        out = []
        for q, (D, R_, O) in zip(RS, s.cnt):
            d, r, o = s.at(D, c), np.maximum(s.at(R_, c), 1e-9), s.at(O, c)
            V = 4 / 3 * np.pi * q**3 / s.h**3
            ne = r * V  # expected galaxies in the sphere
            sh = ne / (ne + 1 / 0.3)
            out += [(d / r - 1) * sh, np.clip(o, 0, 1)]  # shrink noisy contrasts
            if q == 20.0:
                nx = np.log(np.maximum(ne, 0.05))
                out += [nx, (d / r - 1) * nx]
        return np.stack(out, 1)
