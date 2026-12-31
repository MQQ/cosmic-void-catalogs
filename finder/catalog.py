"""One slice of one survey in, one void catalog out.

    python catalog.py LRG1 NGC /data            large and small voids with our finder -> /data/catalogs/LRG1_NGC_large.fits and _small.fits
    python catalog.py LRG1 NGC /data vide       VIDE 2.0, unchanged -> _vide.fits, with its own edge flag
    python catalog.py LRG1 NGC /data again      measures the voids of the three lists again, without searching again

Every void gets the same measurements, whichever finder found it (measure). A void is clear of the edges when at least 90% of a sphere of two galaxy spacings around its
centre lies inside the survey. Holes count like edges. test_holes.py and test_edges.py show why. VIDE's voids must also be clean by VIDE's own flag.
"""

import os
import sys
import io
import glob
import time
import shutil
import subprocess
import contextlib
import numpy as np
import healpy as hp
import voids
import surveys
from surveys import CAPS, SLICES, dist, redshift, load, sky

STEP, FAR = 2.0, 100.0  # galaxies are counted in shells of 2 Mpc/h out to 100
SPHERES = (
    10.0,
    16.0,
    20.0,
    30.0,
    44.0,
)  # whole shells. Until version 1.1 the second and the last were called 15 and 45, and held 16 and 44


def measure(p, c, s):
    """for voids centred at c: galaxies and expected galaxies in spheres, the radius at which a sphere holds half the expected number, and the share of spheres inside the survey. s is
    the galaxy spacing"""
    n = int(FAR / STEP)
    D, E = (np.cumsum(voids.profile(c, x, w, STEP, n), 1) for x, w in ((p.g, p.wg), (p.r, p.wr)))
    N = np.cumsum(voids.profile(c, p.g, np.ones(len(p.g)), STEP, n), 1)
    r = STEP * np.arange(1, n + 1)
    q = D / np.maximum(E, 1e-9)
    half = np.full(len(c), np.nan)
    up = (q[:, :-1] < 0.5) & (q[:, 1:] >= 0.5) & (r[None, :-1] >= 6)
    k = up.any(1)
    j = n - 2 - np.argmax(up[k][:, ::-1], 1)
    a, b = q[k, j], q[k, j + 1]
    half[k] = r[j] + STEP * (0.5 - a) / (b - a)
    out = dict(r_half=half)
    at = lambda R: int(round(R / STEP)) - 1
    for R in SPHERES:
        out['n%d' % R], out['w%d' % R], out['e%d' % R] = N[:, at(R)], D[:, at(R)], E[:, at(R)]
    for R in (20.0, 30.0):
        out['cover%d' % R] = p.outline.cover(c, R)
    out['cover'] = p.outline.cover(c, 2 * s)
    out['clear'] = out['cover'] >= 0.9
    return out


def spacing(name, folder):
    """one mean spacing for both caps"""
    v = n = 0
    for cap in CAPS:
        q = load(name, cap, folder, 0.0, 0)
        v += q.n * q.spacing**3
        n += q.n
    return (v / n) ** (1 / 3)


def tilt(c, axes):
    n = c / np.sqrt((c**2).sum(1))[:, None]
    return {
        'mu%d' % (a + 1): np.abs((axes[:, a] * n).sum(1)) for a in range(3)
    }  # |cos| of the angle between each axis and the line of sight


def ours(p, sigma, s):
    v = voids.Sample(p.g, p.r, p.wg, p.wr, p.outline).find(sigma=sigma)
    d = np.sqrt((v['pos'] ** 2).sum(1))
    k = (d >= p.d0) & (d < p.d1)
    c = v['pos'][k]
    e = v['curvature'][k]
    return dict(
        x=c,
        depth=v['depth'][k],
        r_core=v['r_core'][k],
        r_zone=v['r_zone'][k],
        curve1=e[:, 0],
        curve2=e[:, 1],
        curve3=e[:, 2],
        **tilt(c, v['axes'][k]),
        sigma=np.full(k.sum(), sigma),
        **measure(p, c, s),
    )


def vide(p, work, s, threads=voids.NT, hide=2.5):
    """VIDE 2.0 in its survey mode, with its own example settings. Its voids keep its own edge flag. Holes and gaps narrower than hide galaxy spacings are not in the map that VIDE gets:
    it would call nearly every void near one of them an edge void (test_vide.py). A void is clear when VIDE's flag and our own rule both say so
    """
    import vide as V
    from vide.util.catalog_util import loadVoidCatalog

    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    n = len(p.g)
    ra, dec, z = sky(p.g)
    seen = p.outline.close(0.5 * hide * s / ((p.d0**3 + p.d1**3) / 2) ** (1 / 3)) if hide else p.outline
    hp.write_map(work + '/mask.fits', seen.sky.astype(float), dtype=np.float64)
    np.savetxt(
        work + '/gal.dat',
        np.c_[np.arange(n), np.arange(n), np.arange(n), ra, dec, z * 299792.458, np.ones(n), np.ones(n)],
        fmt='%d %d %d %.8f %.8f %.6f %g %g',
    )
    t = open(
        glob.glob(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                '..',
                'finders',
                'vide_public',
                'examples',
                'observation',
                'example_observation.py',
            )
        )[0]
    ).read()
    for a, b in {
        'numThreads = "auto"': 'numThreads = %d' % threads,
        '"example_observation.dat"': '"gal.dat"',
        'example_observation_mask.fits': 'mask.fits',
        'fullName = "example_observation"': 'fullName = "s"',
        'zBoundary = (0.0, 0.15)': 'zBoundary = (%.6f, %.6f)'
        % (redshift(p.outline.r0), redshift(p.outline.r1)),
        'omegaM = 0.3,': 'omegaM = %g,' % surveys.OM,
    }.items():
        assert a in t, a
        t = t.replace(a, b)
    open(work + '/p.py', 'w').write(t)
    b = os.path.dirname(sys.executable)
    run = subprocess.run(
        [b + '/vide', 'p.py'],
        cwd=work,
        capture_output=True,
        text=True,
        env=dict(os.environ, PATH=b + ':' + os.environ['PATH']),
    )
    open(work + '/run.log', 'w').write(run.stdout + run.stderr)
    made = glob.glob(work + '/sample_*/void_database.out')
    if not made:
        raise RuntimeError('VIDE failed, see ' + work + '/run.log')
    with contextlib.redirect_stdout(io.StringIO()):
        v = loadVoidCatalog(os.path.dirname(made[0])).voids
    c = np.array(v['macrocenter'], float)
    d = np.sqrt((c**2).sum(1))
    k = (d >= p.d0) & (d < p.d1)
    c = c[k]
    shutil.rmtree(work)
    m = measure(p, c, s)
    edge = np.array(v['is_contaminated'], int)[k]
    m['clear'] &= edge == 0
    return dict(
        x=c,
        r_vide=np.array(v['radius'], float)[k],
        vide_edge=edge,
        vide_galaxies=np.array(v['numPart'], int)[k],
        **{
            'vide_' + a: np.array(v[b], float)[k]
            for a, b in (('contrast', 'densCon'), ('central', 'centralDen'), ('ellipticity', 'ellipticity'))
        },
        **m,
    )


def table(p, v, s):
    from astropy.table import Table

    c = v.pop('x')
    ra, dec, z = sky(c)
    t = Table()
    o = np.argsort(-(v['r_core'] if 'r_core' in v else v['r_vide']))
    t['id'] = np.arange(len(o))
    t['ra'], t['dec'], t['z'] = ra[o], dec[o], z[o]
    for i, a in enumerate(('x_mpch', 'y_mpch', 'z_mpch')):
        t[a] = c[o, i]
    for k, q in v.items():
        t[k] = np.asarray(q)[o].astype('f4' if np.asarray(q).dtype.kind == 'f' else q.dtype)
    t.meta.update(
        SLICE=p.name,
        CAP=p.cap,
        ZMIN=p.z0,
        ZMAX=p.z1,
        NGAL=p.n,
        AREA=round(p.area, 1),
        SPACING=round(s, 4),
        OMEGAM=surveys.OM,
    )
    return t


if __name__ == '__main__':
    name, cap, folder = sys.argv[1:4]
    mode = (sys.argv[4:] + ['ours'])[0]
    t0 = time.time()
    p = load(name, cap, folder)
    s = spacing(name, folder)
    os.makedirs(folder + '/catalogs', exist_ok=True)
    out = folder + '/catalogs/%s_%s_' % (name, cap)
    if mode == 'ours':
        jobs = {
            'large': lambda: table(p, ours(p, s, s), s),
            'small': lambda: table(p, ours(p, 0.6 * s, s), s),
        }
    if mode == 'vide':
        jobs = {'vide': lambda: table(p, vide(p, folder + '/work/vide_%s_%s' % (name, cap), s), s)}
    if mode == 'again':
        from astropy.table import Table

        def again(f):
            t = Table.read(f)
            t.meta['SPACING'] = round(s, 4)
            m = measure(p, np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1), s)
            if 'vide_edge' in t.colnames:
                m['clear'] &= np.asarray(t['vide_edge']) == 0
            if 'sigma' in t.colnames:
                c = np.stack([np.asarray(t[a], 'f8') for a in ('x_mpch', 'y_mpch', 'z_mpch')], 1)
                m.update(
                    tilt(
                        c,
                        voids.Sample(p.g, p.r, p.wg, p.wr, p.outline).shape(
                            c, float(t['sigma'][0]), np.stack([t['curve%d' % i] for i in (1, 2, 3)], 1)
                        )[1],
                    )
                )
            for k, q in m.items():
                t[k] = np.asarray(q).astype('f4' if np.asarray(q).dtype.kind == 'f' else np.asarray(q).dtype)
            return t

        jobs = {
            k: lambda k=k: again(out + k + '.fits')
            for k in ('large', 'small', 'vide')
            if os.path.exists(out + k + '.fits')
        }
    for k, f in jobs.items():
        t = f()
        t.write(out + k + '.fits', overwrite=True)
        print(
            '%-8s %s %-5s: %6d voids, %6d clear of the edges, %.0f s'
            % (name, cap, k, len(t), t['clear'].sum(), time.time() - t0),
            flush=True,
        )
