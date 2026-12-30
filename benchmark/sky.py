"""Survey-shaped mock: a 25x25 deg patch, 0.43<z<0.70, cut from the periodic box and written as RA, Dec, z with randoms and a HEALPix mask."""

from root import *

sys.path.insert(0, ROOT + '/build/Revolver')
from met import *
import healpy as hp
from python_tools.cosmology import Cosmology

co = Cosmology(omega_m=0.3111)
NS = 128
zmin, zmax = 0.43, 0.70
rmin, rmax = float(co.get_comoving_distance(zmin)), float(co.get_comoving_distance(zmax))
OBS = np.array([512 - (rmin + rmax) / 2, 512.0, 512.0])  # observer, box coordinates; line of sight ~ x
pix = np.arange(hp.nside2npix(NS))
ra, de = hp.pix2ang(NS, pix, lonlat=True)
ra = (ra + 180) % 360 - 180
mask = ((np.abs(ra) < 12.5) & (np.abs(de) < 12.5)).astype(float)


def tosky(x):
    v = x - OBS
    r = np.sqrt((v**2).sum(1))
    ra = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    de = np.degrees(np.arcsin(v[:, 2] / r))
    return ra, de, r


def tobox(ra, de, z):
    r = co.get_comoving_distance(np.asarray(z, float))
    a, d = np.radians(ra), np.radians(de)
    return np.c_[r * np.cos(d) * np.cos(a), r * np.cos(d) * np.sin(a), r * np.sin(d)] + OBS


def inside(ra, de, r):
    return (r > rmin) & (r < rmax) & (mask[hp.ang2pix(NS, ra % 360, de, lonlat=True)] > 0)


def edge(x):
    """distance to nearest survey edge (Mpc/h), approx"""
    ra, de, r = tosky(x)
    return np.min(
        [
            r - rmin,
            rmax - r,
            r * np.sin(np.radians(np.clip(12.5 - np.abs(ra), -90, 90))) * np.cos(np.radians(de)),
            r * np.sin(np.radians(np.clip(12.5 - np.abs(de), -90, 90))),
        ],
        0,
    )


def survey(p, g, ramp=False, zsp=False, sd=1, nr=20):
    q = gal(p, g)
    x = q[:, :3].copy()
    if zsp:  # displacement along the line of sight; stored for z axis, isotropic use of the same vector
        v = x - OBS
        u = v / np.sqrt((v**2).sum(1))[:, None]
        x = x + u * (q[:, 3:6] * u).sum(1)[:, None]
    rs = np.random.default_rng(sd)
    x = np.where(True, x, x)
    a = tosky(x)
    k = inside(*a)
    x = x[k]
    rr = a[2][k]
    R = []
    need = nr * len(x)
    y = rs.uniform([0, 0, 0], [1024] * 3, (int(need * 4.6), 3))
    b = tosky(y)
    m = inside(*b)
    y = y[m]
    ry = b[2][m]
    if ramp:
        f = lambda r: 1 - 0.8 * (r - rmin) / (rmax - rmin)
        x = x[rs.random(len(x)) < f(rr)]
        y = y[rs.random(len(y)) < f(ry)]
    return x, y


def arr(x):
    a, d, r = tosky(x)
    z = co.get_redshift(r)
    return np.c_[a % 360, d, z]


if __name__ == '__main__':
    print('r range', rmin, rmax, 'corners inside box?')
    x, y = survey('S1', 'g1')
    print(len(x), len(y), x.min(0), x.max(0), 'volume', len(x) / 5e-4 / 1e9)
