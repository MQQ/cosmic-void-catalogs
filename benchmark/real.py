"""Real SDSS DR7 galaxies (volume-limited file shipped with VAST). Disjoint random subsamples of the same real universe -> how many voids does each finder find again?"""

from root import *
import numpy as np

np.bool = bool
import os
import time
import shutil
import contextlib
import io
import logging
from scipy.spatial import cKDTree as T
import healpy as hp
from astropy.table import Table
from astropy.io import fits
from scipy.integrate import quad

OM = 0.3
zt = np.linspace(0, 0.12, 2401)
rt = np.array([quad(lambda q: 2997.92458 / np.sqrt(OM * (1 + q) ** 3 + 1 - OM), 0, z)[0] for z in zt[::40]])
rt = np.interp(zt, zt[::40], rt)
t = Table.read(ROOT + '/finders/VAST/example_scripts/vollim_dr7_cbp_102709.fits')
ra, de, z = [np.asarray(t[c], float) for c in ('ra', 'dec', 'z')]
ZX = 0.1026
k = (z > 0.01) & (z < ZX)
ra, de, z = ra[k], de[k], z[k]
R = np.interp(z, zt, rt)
RX = np.interp(ZX, zt, rt)
xyz = lambda r, a, d: np.c_[
    r * np.cos(np.radians(d)) * np.cos(np.radians(a)),
    r * np.cos(np.radians(d)) * np.sin(np.radians(a)),
    r * np.sin(np.radians(d)),
]
X = xyz(R, ra, de)
NS = 32
pm = np.bincount(hp.ang2pix(NS, ra, de, lonlat=True), minlength=hp.nside2npix(NS))
mask = pm > 0.35 * np.median(pm[pm > 5])
sky = mask.mean() * 4 * np.pi
V = sky / 3 * (RX**3 - np.interp(0.01, zt, rt) ** 3)
NS2 = 128
pix = np.arange(hp.nside2npix(NS2))
a, d = hp.pix2ang(NS2, pix, lonlat=True)
m2 = mask[hp.ang2pix(NS, a, d, lonlat=True)]
bd = np.zeros(len(pix), bool)
nb_ = hp.get_all_neighbours(NS2, pix[m2])
bdp = np.unique(nb_[:, (~m2[nb_]).any(0)])
bdp = bdp[bdp >= 0]
bdp = bdp[~m2[bdp]]
bv = np.array(hp.pix2vec(NS2, bdp)).T
bt = T(bv)


def edge(c):
    r = np.sqrt((c**2).sum(1))
    u = c / r[:, None]
    q = bt.query(u)[0]
    th = 2 * np.arcsin(np.clip(q / 2, 0, 1))
    s = np.where(mask[hp.vec2pix(NS, *u.T)], 1, -1)
    return np.minimum(s * r * np.sin(np.minimum(th, np.pi / 2)), RX - r)


rng = np.random.default_rng(4)


def rand(n):
    out = []
    m = 0
    while m < n:
        u = rng.normal(size=(int(n * 8), 3))
        u /= np.sqrt((u**2).sum(1))[:, None]
        u = u[mask[hp.vec2pix(NS, *u.T)]]
        r = RX * rng.random(len(u)) ** (1 / 3)
        o = u * r[:, None]
        o = o[r > rt[200]]
        out.append(o)
        m += len(o)
    return np.concatenate(out)[:n]


def v2(i, tag):
    """VAST V2 on sky data; returns zones pruned as REVOLVER and as VIDE"""
    from vast.vsquared.zobov import Zobov

    w = f'{ROOT}/benchmark/w/v2_{tag}/'
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w + 'intermediate')
    Table([z[i], ra[i], de[i]], names=['z', 'ra', 'dec']).write(w + 'c.fits')
    c = (
        open(ROOT + '/finders/VAST/example_scripts/DR7_config.ini')
        .read()
        .replace('./vollim_dr7_cbp_102709.fits', w + 'c.fits')
        .replace('Output Directory = ./', 'Output Directory = ' + w)
        .replace('redshift_max  = 0.1\n', f'redshift_max  = {ZX}\n')
    )
    open(w + 'c.ini', 'w').write(c)
    o = {}
    with contextlib.redirect_stdout(io.StringIO()):
        Z = Zobov(w + 'c.ini', verbose=0, num_cpus=1, save_intermediate=False)
        for m in ('REVOLVER', 'VIDE'):
            Z.sortVoids(method=m)
            o[m] = np.c_[np.asarray(Z.vcens), np.asarray(Z.vrads), -np.asarray(Z.vrads)]
    shutil.rmtree(w, ignore_errors=True)
    return o


def versus(x, r):
    from VERSUS import SphericalVoids

    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        s = SphericalVoids(
            data_positions=x.copy(), random_positions=r.copy(), data_cols=['X', 'Y', 'Z'], cellsize=4.0
        )
        s.run_voidfinding(None, void_delta=-0.8, void_overlap=True, void_merge=0.9, threads=2)
    return np.c_[np.asarray(s.position), s.radius]


def proto(x, r, sig):
    from own import Fld

    F = Fld(x, r, sig=sig, cell=min(6.4, sig / 1.9), pad=60.0)
    v = F.voids()
    return v


def vf(x, r):
    """VoidFinder, xyz mode with its own mask in a box"""
    from vast.voidfinder import find_voids
    from vast.voidfinder.voidfinder import wall_field_separation
    from vast.voidfinder.multizmask import generate_mask

    raise NotImplementedError


if __name__ == '__main__':
    print(
        len(X),
        'galaxies, area %.0f deg2, volume %.2e, n=%.2e' % (sky * (180 / np.pi) ** 2, V, len(X) / V),
        'edge test',
        np.percentile(edge(X), [1, 10, 50, 90]).round(1),
    )
