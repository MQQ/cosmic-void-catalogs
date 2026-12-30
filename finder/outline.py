"""The outline of a survey: which part of space it has seen. Voids are judged by this true outline, not by one guessed from the random points."""

import numpy as np
import healpy as hp

_g = np.random.default_rng(1)
_n = _g.normal(size=(500, 3))
_BALL = _n / np.sqrt((_n**2).sum(1))[:, None] * _g.random((500, 1)) ** (1 / 3)
_BELL = _g.normal(size=(500, 3))
del _n


class Outline:
    """sky: a HEALPix map (ring order), true where the survey observed. r0, r1: the limits in distance, Mpc/h. The observer sits at the origin, and z points north"""

    def __init__(s, sky, r0, r1):
        s.sky = np.asarray(sky, bool)
        s.nside = hp.npix2nside(len(s.sky))
        s.r0, s.r1 = float(r0), float(r1)

    def inside(s, x):
        r = np.sqrt((x**2).sum(1))
        return s.sky[hp.vec2pix(s.nside, x[:, 0], x[:, 1], x[:, 2])] & (r > s.r0) & (r < s.r1)

    def volume(s):
        return 4 * np.pi * s.sky.mean() * (s.r1**3 - s.r0**3) / 3

    def _share(s, x, u):
        n = np.zeros(len(x))
        for q in u:
            n += s.inside(x + q)
        return n / len(u)

    def cover(s, x, R):
        return s._share(x, _BALL * R)  # share of a sphere of radius R that was observed

    def window(s, x, sigma):
        return s._share(x, _BELL * sigma)  # the same for a Gaussian

    def close(s, theta):
        """fill the holes and gaps narrower than 2 theta (radians): grow the outline by theta, then shrink it again"""
        a = _grow(s.sky, s.nside, theta)
        return Outline(~_grow(~a, s.nside, theta), s.r0, s.r1)


def _grow(m, nside, theta):
    v = np.array(hp.pix2vec(nside, np.arange(len(m)))).T
    nb = hp.get_all_neighbours(nside, np.arange(len(m)))
    edge = m & ~m[nb].all(0)
    out = m.copy()
    from scipy.spatial import cKDTree

    d, _ = (
        cKDTree(v[edge]).query(v[~m], distance_upper_bound=2 * np.sin(theta / 2), workers=4)
        if edge.any()
        else (np.full((~m).sum(), np.inf), 0)
    )
    out[~m] = np.isfinite(d)
    return out
