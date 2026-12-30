"""Survey-shaped mocks cut from a periodic universe, and the finders run on them the way their authors intend.
Footprints: 'full' = a plain 60 x 40 degree patch; 'patchy' = DESI-DR1-like tiles of 1.6 degrees, up to four layers, with completeness set by the number of tiles.
"""

import sys
import os
import time
import shutil
import subprocess
import glob
import numpy as np
import healpy as hp
from paths import *

sys.path[:0] = [REVOLVER, os.path.join(ROOT, 'prototype')]
import lib
from scipy.spatial import cKDTree
from python_tools.cosmology import Cosmology

CO = Cosmology(omega_m=0.3111)
ZMIN, ZMAX = 0.43, 0.70
RMIN, RMAX = float(CO.get_comoving_distance(ZMIN)), float(CO.get_comoving_distance(ZMAX))
NS = 256
L = 1024.0
W = EDGE
RA, DE = hp.pix2ang(NS, np.arange(hp.nside2npix(NS)), lonlat=True)
RA = (RA + 180) % 360 - 180
OBS = np.array([512.0 - (RMIN + RMAX) / 2, 512.0, 512.0])


def footprint(kind, seed=5):
    box = (abs(RA) < 30) & (abs(DE) < 20)
    if kind == 'full':
        return box.astype(float)
    rng = np.random.default_rng(seed)
    B0 = rng.uniform([-33, -23], [33, 23], (60, 2))
    s0 = rng.normal(size=60)
    v = np.array(hp.ang2vec(RA[box], DE[box], lonlat=True))
    nt = np.zeros(box.sum(), int)
    for layer in range(4):
        # tile centres on a triangular grid, 2.9 degrees apart, shifted from layer to layer; whole blocks of sky are not observed yet
        o = rng.random(2) * 2.9
        c = []
        for i, d in enumerate(np.arange(-23, 24, 2.9 * 0.866)):
            for a in np.arange(-36, 36, 2.9):
                c.append((o[0] + (a + (i % 2) * 1.45) / np.cos(np.radians(min(abs(d + o[1]), 25))), d + o[1]))
        c = np.array(c)
        f = np.zeros(len(c))
        B = rng.uniform([-33, -23], [33, 23], (60, 2))
        s = rng.normal(size=60)
        for b, q in zip(np.r_[B0, B], np.r_[s0, 0.5 * s]):
            f += q * np.exp(-0.5 * ((c[:, 0] - b[0]) ** 2 + (c[:, 1] - b[1]) ** 2) / 4.5**2)
        done = f > np.quantile(f, [0.42, 0.5, 0.6, 0.7][layer])
        t = cKDTree(hp.ang2vec(c[done, 0], c[done, 1], lonlat=True))
        d = t.query_ball_point(v, 2 * np.sin(np.radians(1.6) / 2))
        nt += np.array([len(q) for q in d])
    m = np.zeros(len(RA))
    m[box] = 1 - 0.5**nt
    return m


def sky(x):
    v = x - OBS
    r = np.sqrt((v**2).sum(1))
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])), np.degrees(np.arcsin(v[:, 2] / r)), r


def comp(x, m):
    a, d, r = sky(x)
    return np.where((r > RMIN) & (r < RMAX), m[hp.ang2pix(NS, a % 360, d, lonlat=True)], 0.0)


def copies(x):
    """periodic copies that fill the survey volume. returns positions and the index of the original"""
    o, k = [], []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                y = x + np.array([a, b, c]) * L
                s = y - OBS
                r = np.sqrt((s**2).sum(1))
                m = (
                    (r > RMIN - 30)
                    & (r < RMAX + 30)
                    & (s[:, 0] > 0)
                    & (abs(s[:, 1]) < 0.53 * r)
                    & (abs(s[:, 2]) < 0.37 * r)
                )
                o.append(y[m])
                k.append(np.where(m)[0])
    return np.concatenate(o), np.concatenate(k)


def cover(c, m, R=20.0, n=400, seed=1):
    """share of a sphere of radius R around each point that lies inside the survey"""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 3))
    u *= (R * rng.random(n) ** (1 / 3) / np.sqrt((u**2).sum(1)))[:, None]
    b = (m > 0).astype(float)
    return np.array([comp(q + u, b).mean() for q in c])


def mock(u, g, m, dilute, seed=1, nr=15):
    x, _ = lib.galaxies(UNI + '%s_%s.f32' % (u, g), 2, 0.0)
    x = copies(x)[0]
    rng = np.random.default_rng(seed)
    w = comp(x, m)
    x = x[rng.random(len(x)) < (w if dilute else w > 0)]
    hi = OBS + np.array([RMAX, 0.53 * RMAX, 0.37 * RMAX])
    lo = OBS + np.array([RMIN * 0.8, -0.53 * RMAX, -0.37 * RMAX])
    nb = 3.6e-4 * nr * (hi - lo).prod()
    y = rng.uniform(lo, hi, (int(nb), 3))
    w = comp(y, m)
    y = y[rng.random(len(y)) < (w if dilute else w > 0)]
    return x, y


def rdz(x):
    a, d, r = sky(x)
    return np.c_[a % 360, d, CO.get_redshift(r)]


def xyz(a, d, z):
    r = CO.get_comoving_distance(np.asarray(z, float))
    a, d = np.radians(a), np.radians(d)
    return np.c_[r * np.cos(d) * np.cos(a), r * np.cos(d) * np.sin(a), r * np.sin(d)] + OBS


def run_revolver(x, y, m, tag, zobov=False):
    d = f'{W}rev_{tag}/'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    np.save(d + 'd.npy', rdz(x))
    np.save(d + 'r.npy', rdz(y))
    hp.write_map(d + 'm.fits', (m > 0).astype(float), overwrite=True)
    open(d + 'p.py', 'w').write(
        f"handle='h'\noutput_folder='{d}'\ndo_recon=False\nomega_m=0.3111\ntracer_file='{d}d.npy'\ntracer_file_type=2\nis_box=False\nz_low_cut={ZMIN}\nz_high_cut={ZMAX}\nz_min={ZMIN}\nz_max={ZMAX}\nrandom_file='{d}r.npy'\nrandom_file_type=2\nrun_voxelvoids={not zobov}\nrun_zobov={zobov}\nmask_file='{d}m.fits'\nuse_z_wts=False\nuse_syst_wts=False\nuse_completeness_wts=False\nverbose=True\nnthreads=1\n"
    )
    r = subprocess.run(
        [sys.executable, '-W', 'ignore', 'revolver.py', '--par', d + 'p.py'],
        cwd=REVOLVER,
        capture_output=True,
        text=True,
    )
    open(d + 'run.log', 'w').write(r.stdout + r.stderr)
    f = d + ('zobov' if zobov else 'voxel') + '-Voids_cat.txt'
    if not os.path.exists(f):
        raise RuntimeError(r.stdout[-800:] + r.stderr[-1500:])
    a = np.loadtxt(f)
    return dict(pos=xyz(a[:, 1], a[:, 2], a[:, 3]), R=a[:, 4], raw=a)


def run_vide(x, m, tag, wt=None, nthreads=2):
    """VIDE 2.0 in its survey mode. wt: completeness at each galaxy, multiplied into the cell volumes as VIDE's weightsFile"""
    d = f'{W}vide_{tag}/'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    q = rdz(x)
    n = len(q)
    hp.write_map(d + 'mask.fits', (m > 0).astype(float), overwrite=True, dtype=np.float64)
    np.savetxt(
        d + 'gal.dat',
        np.c_[
            np.arange(n),
            np.arange(n),
            np.arange(n),
            q[:, 0],
            q[:, 1],
            q[:, 2] * 299792.458,
            np.ones(n),
            np.ones(n),
        ],
        fmt='%d %d %d %.8f %.8f %.6f %g %g',
    )
    if wt is not None:
        np.save(d + 'w.npy', wt.astype('f4'))
    t = open(VIDE + '/examples/observation/example_observation.py').read()
    for a, b in {
        'numThreads = "auto"': f'numThreads = {nthreads}',
        '"example_observation.dat"': '"gal.dat"',
        'example_observation_mask.fits': 'mask.fits',
        'fullName = "example_observation"': 'fullName = "s"',
        'zBoundary = (0.0, 0.15)': f'zBoundary = ({ZMIN}, {ZMAX})',
        'omegaM = 0.3,': 'omegaM = 0.3111,',
        'weightsFile = None': 'weightsFile = None' if wt is None else f"weightsFile = '{d}w.npy'",
    }.items():
        assert a in t, a
        t = t.replace(a, b)
    open(d + 'p.py', 'w').write(t)
    t0 = time.time()
    r = subprocess.run(
        [BIN + '/vide', 'p.py'],
        cwd=d,
        capture_output=True,
        text=True,
        env=dict(os.environ, PATH=BIN + ':' + os.environ['PATH']),
    )
    open(d + 'run.log', 'w').write(r.stdout + r.stderr)
    s = glob.glob(d + 'sample_*')
    if not s or not os.path.exists(s[0] + '/void_database.out'):
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
    import contextlib
    import io
    from vide.util.catalog_util import loadVoidCatalog

    with contextlib.redirect_stdout(io.StringIO()):
        v = loadVoidCatalog(s[0]).voids
    p = np.array(v['macrocenter'], float) + OBS
    return dict(
        pos=p,
        R=np.array(v['radius'], float),
        clean=np.array(v['is_contaminated']) == 0,
        central=np.array(v['is_central']) == 1,
        sec=time.time() - t0,
    )


def run_layer(x, y):
    from voidlayer import Survey

    s = Survey(x, y, smooth=3.6e-4 ** (-1 / 3))
    v = s.find()
    return v
