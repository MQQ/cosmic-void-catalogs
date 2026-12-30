"""voidlayer: find voids in a galaxy survey and give each one a tested chance of being truly empty.

Prototype, 24 December 2026. Needs numpy, scipy, numba, scikit-learn.

Input: Cartesian positions in Mpc/h of galaxies and of a random catalogue with the same mask, n(z) and
completeness, plus optional weights for both. Nothing here assumes a periodic box or a constant density.

  1. Smooth galaxies and randoms with one Gaussian (sigma = mean galaxy spacing) and take the ratio.
  2. Watershed on the grid, comparing each cell with all 26 neighbours. One valley = one void.
  3. r_half: the sphere around the centre inside which galaxies are at half their expected number.
  4. p_empty: chance that the matter around the centre is truly low, from a model trained on mocks.
  5. coverage: share of a 20 Mpc/h sphere around the centre that lies inside the survey.
"""

import os

import numpy as np
import numba as nb
import scipy.fft as sf
from scipy.ndimage import binary_dilation, map_coordinates
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RADII = (15.0, 20.0, 30.0, 45.0)  # spheres (Mpc/h) whose galaxy counts feed p_empty
R_STEPS = np.arange(8.0, 81.0, 4.0)  # radii tried for r_half
WORKERS = max(1, (os.cpu_count() or 2) // 2)  # threads for the Fourier transforms: half the cores at most


@nb.njit(cache=True)
def _deposit(x, w, n):
    """Cloud-in-cell. x in cell units, cell centres at i + 0.5. Open edges."""
    d = np.zeros((n, n, n))
    for q in range(len(x)):
        X, Y, Z = x[q, 0] - 0.5, x[q, 1] - 0.5, x[q, 2] - 0.5
        i, j, k = int(np.floor(X)), int(np.floor(Y)), int(np.floor(Z))
        a, b, c = X - i, Y - j, Z - k
        for e in range(2):
            for f in range(2):
                for g in range(2):
                    I, J, K = i + e, j + f, k + g
                    if 0 <= I < n and 0 <= J < n and 0 <= K < n:
                        d[I, J, K] += w[q] * (a if e else 1 - a) * (b if f else 1 - b) * (c if g else 1 - c)
    return d


@nb.njit(cache=True)
def _watershed(f):
    """Each cell steps to its lowest neighbour (26-connected) until it reaches a minimum."""
    n = f.shape[0]
    p = np.empty(n**3, np.int64)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                low = f[i, j, k]
                w = m = (i * n + j) * n + k
                for a in range(max(i - 1, 0), min(i + 2, n)):
                    for b in range(max(j - 1, 0), min(j + 2, n)):
                        for c in range(max(k - 1, 0), min(k + 2, n)):
                            if f[a, b, c] < low:
                                low = f[a, b, c]
                                m = (a * n + b) * n + c
                p[w] = m
    for q in range(n**3):
        r = q
        while p[r] != r:
            r = p[r]
        s = q
        while p[s] != r:
            t = p[s]
            p[s] = r
            s = t
    return p


class Survey:
    """Galaxies and randoms on a padded grid, ready for void finding."""

    def __init__(self, gal, ran, w_gal=None, w_ran=None, smooth=None, cell=None, pad=80.0, min_cover=0.5):
        w_gal = np.ones(len(gal)) if w_gal is None else np.asarray(w_gal, float)
        w_ran = np.ones(len(ran)) if w_ran is None else np.asarray(w_ran, float)
        lo, hi = ran.min(0) - pad, ran.max(0) + pad
        self.origin, side = lo, float((hi - lo).max())
        if smooth is None:  # mean spacing from the volume the randoms fill
            h = max(4.0, side / 128)
            filled = len(np.unique(np.floor((ran - lo) / h).astype(int) @ [10**8, 10**4, 1])) * h**3
            smooth = (filled / w_gal.sum()) ** (1 / 3)
        self.smooth, cell = smooth, cell or smooth / 2
        n = self.n = sf.next_fast_len(int(np.ceil(side / cell)))
        self.h = h = side / n
        k = np.fft.fftfreq(n, h) * 2 * np.pi
        kz = np.fft.rfftfreq(n, h) * 2 * np.pi
        self.k = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz**2)
        D = _deposit((gal - lo) / h, w_gal, n)
        R = _deposit((ran - lo) / h, w_ran, n) * w_gal.sum() / w_ran.sum()
        g = np.exp(-0.5 * (self.k * smooth) ** 2)
        Rg, R1 = self._filter(R, g), self._filter(R, np.exp(-0.5 * (self.k * 1.5 * h) ** 2))
        # inside the survey = at least half the local density of randoms. Two passes, so the border sits on the edge.
        inside = R1 > 0.05 * np.median(R[R > 0])
        for _ in range(2):
            inside = (R1 > 0.5 * Rg / np.maximum(self._filter(inside.astype(float), g), 1e-3)) & inside
        self.cover = self._filter(inside.astype(float), g)
        self.ok = inside & (self.cover > min_cover)
        self.delta = np.where(self.ok, self._filter(D, g) / np.maximum(Rg, 1e-9) - 1, 9.0)
        occ = inside.astype(float)
        self._d, self._r, self._o = (sf.rfftn(a, workers=WORKERS) for a in (D, R, occ))

    def _filter(self, a, window):
        return sf.irfftn(sf.rfftn(a, workers=WORKERS) * window, s=a.shape, workers=WORKERS)

    def _sphere(self, fk, R):
        q = self.k * R
        q[0, 0, 0] = 1
        w = 3 * (np.sin(q) - q * np.cos(q)) / q**3
        w[0, 0, 0] = 1
        return sf.irfftn(fk * w, s=(self.n,) * 3, workers=WORKERS)

    def _at(self, field, c):
        return map_coordinates(field, ((c - self.origin) / self.h - 0.5).T, order=1, mode='nearest')

    def find(self):
        """Void list as a dict of arrays. Every valley whose floor is below the mean density counts."""
        f, n = self.delta, self.n
        root, inv = np.unique(_watershed(f), return_inverse=True)
        core = np.bincount(inv.ravel(), ((f < 0) & self.ok).ravel().astype(float))
        i, j, k = root // n**2, root // n % n, root % n
        rim = binary_dilation(
            ~self.ok, np.ones((3, 3, 3), bool)
        )  # a floor on the survey rim is not a proven minimum
        keep = (f[i, j, k] < 0) & ~rim[i, j, k]
        i, j, k, core = i[keep], j[keep], k[keep], core[keep]
        c = np.stack([i, j, k], 1).astype(float)
        f0 = f[i, j, k]
        for a in range(3):  # sub-cell position from a parabola on each axis
            o = np.eye(3, dtype=int)[a]
            fp = f[np.minimum(i + o[0], n - 1), np.minimum(j + o[1], n - 1), np.minimum(k + o[2], n - 1)]
            fm = f[np.maximum(i - o[0], 0), np.maximum(j - o[1], 0), np.maximum(k - o[2], 0)]
            step = 0.5 * (fm - fp) / np.maximum(fm + fp - 2 * f0, 1e-9)
            c[:, a] += np.where((fp < 8) & (fm < 8), np.clip(step, -0.5, 0.5), 0)
        pos = (c + 0.5) * self.h + self.origin
        v = dict(pos=pos, delta_min=f0, r_core=(3 * core * self.h**3 / 4 / np.pi) ** (1 / 3))
        # one radius for every void: where the mean galaxy count inside a sphere first reaches half the expected one
        prof = np.stack(
            [
                self._at(self._sphere(self._d, r), pos)
                / np.maximum(self._at(self._sphere(self._r, r), pos), 1e-9)
                for r in R_STEPS
            ],
            1,
        )
        v['r_half'] = np.full(len(pos), np.nan)
        for q, p in enumerate(prof):
            up = np.where((p[:-1] < 0.5) & (p[1:] >= 0.5))[0]
            if len(up):
                s = up[-1]
                v['r_half'][q] = R_STEPS[s] + (R_STEPS[s + 1] - R_STEPS[s]) * (0.5 - p[s]) / (p[s + 1] - p[s])
        feats = []
        for r in RADII:
            d, e = self._at(self._sphere(self._d, r), pos), np.maximum(
                self._at(self._sphere(self._r, r), pos), 1e-9
            )
            cov = np.clip(self._at(self._sphere(self._o, r), pos), 0, 1)
            expect = e * 4 / 3 * np.pi * (r / self.h) ** 3  # galaxies expected in the sphere
            feats += [(d / e - 1) * expect / (expect + 3.3), cov]
            if r == 20.0:
                v['coverage'], ln = cov, np.log(np.maximum(expect, 0.05))
                feats += [ln, (d / e - 1) * ln]
        v['features'] = np.stack(feats, 1)
        return v


class EmptyScore:
    """Chance that a void is truly empty. Train on mocks where the matter is known; check on mocks it never saw."""

    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=1000))

    def fit(self, features, truly_empty):
        self.model.fit(features, truly_empty)
        return self

    def __call__(self, features):
        return self.model.predict_proba(features)[:, 1]


def reliability(p, truth, edges=(0, 0.2, 0.4, 0.6, 0.8, 1.0001)):
    """Rows of (mean score, true share, number of voids): a good score has the first two equal."""
    return [
        (p[m].mean(), truth[m].mean(), int(m.sum()))
        for a, b in zip(edges, edges[1:])
        if (m := (p >= a) & (p < b)).any()
    ]
