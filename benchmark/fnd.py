"""Wrappers around the real codes. Each returns array [x,y,z,R,score] for a periodic cube."""

import numpy as np
import os
import subprocess
import sys
import time
import shutil
import contextlib
import io
import logging
from root import *

W = ROOT + '/benchmark/w'
B = ROOT + '/build'
PY = sys.executable
os.environ.setdefault('OMP_NUM_THREADS', '2')


def gal(pre, g, zsp=False, L=1024.0):
    p = np.fromfile(f'{ROOT}/benchmark/{pre}_{g}.f32', 'f4').reshape(-1, 6).astype('f8')
    x = p[:, :3].copy()
    if zsp:
        x[:, 2] += p[:, 5]
    return x % L


def uniq(x, L):
    x = x % L
    x[x >= L] = 0
    _, i = np.unique(np.round(x, 5), axis=0, return_index=True)
    return x[np.sort(i)]


def vide(x, L, tag='t', full=False, merge=1e-9):
    import pyvide

    d = f'{W}/vide_{tag}'
    shutil.rmtree(d, ignore_errors=True)
    with contextlib.redirect_stdout(io.StringIO()):
        c = pyvide.identify_voids(
            saveDir=d,
            saveName='r',
            boxLen=L,
            positions=uniq(x, L),
            VIDE_mode='pyvide',
            numDivisions=2,
            mergingThreshold=merge,
            verbose=False,
            overwrite=True,
            numThreads=2,
            outputs='minimal' if False else 'full',
        )
    a = np.c_[c.macrocenter, c.radius, c.densCon, c.coreDens, c.circumcenter]
    shutil.rmtree(d, ignore_errors=True)
    return a if full else a[:, :5]


def versus(x, L, radii=None, delta=-0.8, cell=4.0, merge=0.9, overlap=True, full=False):
    from VERSUS import SphericalVoids

    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        v = SphericalVoids(
            data_positions=x.astype('f8'),
            boxsize=np.array([L] * 3),
            boxcenter=np.array([L / 2] * 3),
            cellsize=cell,
        )
        v.run_voidfinding(radii, void_delta=delta, void_overlap=overlap, void_merge=merge, threads=2)
    logging.disable(logging.NOTSET)
    a = np.c_[np.asarray(v.position) % L, v.radius, -np.asarray(v.radius)]
    return (a, v) if full else a


def exodus(x, L, rmin=15.0, rmax=62.0, delta=-0.8, cell=4.0, **kw):
    import pysif

    pysif.system_init() if not getattr(pysif, '_up', 0) else None
    pysif._up = 1
    pysif.set_setting('fft_tuning_max_gib', '0')
    xx = x.astype(pysif.real)
    f = pysif.field_from_numpy(xx[:, 0].copy(), xx[:, 1].copy(), xx[:, 2].copy())
    n = int(L / cell)
    g = pysif.Grid(n_cells=n, box_length=L)
    g.assign(f, scheme='cic')
    g.to_density_contrast()
    r = np.exp(np.arange(np.log(rmin), np.log(rmax), 0.05)).astype(pysif.real)
    m = pysif.ChainMesh(
        n_cells=pysif.finders.suggest_mesh_cells(n_particles=len(x), box_length=L, max_radius=float(r.max())),
        box_length=L,
        field=f,
    )
    c = pysif.finders.exodus_raw(grid=g, mesh=m, radii=r, threshold=delta, checkpoint=False, **kw)
    return np.c_[
        np.asarray(c.cx), np.asarray(c.cy), np.asarray(c.cz), np.asarray(c.radii), -np.asarray(c.radii)
    ].astype('f8')


def voxel(x, L, tag='v'):
    """REVOLVER voxel route, called through its own class"""
    d = f'{W}/vox_{tag}/'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    np.save(d + 't.npy', x)
    open(d + 'p.py', 'w').write(
        f"handle='h'\noutput_folder='{d}'\ndo_recon=False\ntracer_file='{d}t.npy'\ntracer_file_type=2\nis_box=True\nbox_length={L}\nrun_voxelvoids=True\nrun_zobov=False\nuse_barycentres=True\n"
    )
    r = subprocess.run(
        [PY, '-W', 'ignore', 'revolver.py', '--par', d + 'p.py'],
        cwd=B + '/Revolver',
        capture_output=True,
        text=True,
    )
    f = d + 'voxel-Voids_cat.txt'
    if not os.path.exists(f):
        raise RuntimeError(r.stdout[-800:] + r.stderr[-1500:])
    a = np.loadtxt(f)
    b = np.loadtxt(d + 'barycentres/voxel-Voids_baryC_cat.txt')
    shutil.rmtree(d)
    return np.c_[
        a[:, 1:4], a[:, 4], a[:, 5], b[:, 1:4], a[:, 6]
    ]  # min-density voxel centre, R, delta_min, barycentre, avg


def zobovR(x, L, tag='z', div=2):
    d = f'{W}/zob_{tag}/'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    np.save(d + 't.npy', uniq(x, L))
    open(d + 'p.py', 'w').write(
        f"handle='h{tag}'\noutput_folder='{d}'\ndo_recon=False\ntracer_file='{d}t.npy'\ntracer_file_type=2\nis_box=True\nbox_length={L}\nrun_voxelvoids=False\nrun_zobov=True\nuse_barycentres=False\nzobov_box_div={div}\nzobov_buffer=0.08\n"
    )
    r = subprocess.run(
        [PY, '-W', 'ignore', 'revolver.py', '--par', d + 'p.py'],
        cwd=B + '/Revolver',
        capture_output=True,
        text=True,
    )
    f = d + 'Voids_cat.txt'
    if not os.path.exists(f):
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
    a = np.loadtxt(f)
    shutil.rmtree(d)
    return a[:, 1:]


def dive(x, L, tag='d', rcut=0):
    fi, fo = f'{W}/dv{tag}.in', f'{W}/dv{tag}.out'
    np.savetxt(fi, uniq(x, L), fmt='%.5f')
    subprocess.run(
        [B + '/dive/DIVE', '-i', fi, '-o', fo, '-l', '0', '-u', str(L)], check=True, capture_output=True
    )
    a = np.fromstring(open(fo).read(), sep=' ').reshape(-1, 4)
    os.remove(fi)
    os.remove(fo)
    return a[a[:, 3] > rcut]


def bitvf_(x, L, nrec=8, seed=1, sigma=1.0, cell=None):
    import bitvf
    import otswap

    ot = otswap.Config(n_realizations=nrec, seed=seed)
    ot.verbosity = 'quiet' if 'quiet' in str(getattr(otswap, 'Verbosity', 'quiet')) else ot.verbosity
    c = bitvf.BoxConfig()
    c.ot = ot
    c.limits = ((0.0, 0.0, 0.0), (L, L, L))
    c.periodic = True
    if sigma != 1.0:
        c.voids.smoothing.sigma = sigma
    if cell:
        c.voids.divergence_cell_size = cell
    return bitvf.run_box(x, config=c)


def avism(x, L, v=None, n=256, k=32, d1=-0.6, d2=10.0, g=0.25, tag='a', h=0.6766, om=0.3111, z=0.5, rmin=8.0):
    """x in Mpc/h; v = RSD displacement (Mpc/h) -> km/s. v None -> linear theory (velocity flag 0)"""
    d = f'{W}/av_{tag}'
    shutil.rmtree(d, ignore_errors=True)
    for q in ('config', 'input_data', 'output_files', 'output'):
        os.makedirs(f'{d}/{q}')
    from scipy.io import FortranFile as FF

    X = (x / h - L / 2 / h).astype('f4')
    Lb = L / h
    N = len(x)
    f = FF(d + '/input_data/bin_file_part00001', 'w')
    f.write_record(np.int64(N), np.float32(z))
    for a in range(3):
        f.write_record(np.clip(X[:, a], -Lb / 2 + 1e-3, Lb / 2 - 1e-3).astype('f4'))
    if v is not None:
        fac = 100 * h * np.sqrt(om * (1 + z) ** 3 + 1 - om) / (1 + z) / h  # dx[Mpc/h] -> km/s
        for a in range(3):
            f.write_record((v[:, a] * fac).astype('f4'))
    f.write_record(np.full(N, 1e13, 'f4'))
    f.close()
    c = open(B + '/AVISM/config/voids.dat').read().split('\n')

    def setl(key, val):
        for i, l in enumerate(c):
            if l.strip().startswith(key):
                c[i + 1] = val
                return
        raise KeyError(key)

    setl('files: first', '1,1,1')
    setl('cells for the coarser', f'{n},{n},{n}')
    setl('min and max levels', '0,0')
    setl('Hubble constant', f'{h},{om}')
    setl('box size', f'{Lb}')
    setl('periodic boundary', '1')
    setl('maximum number of voids', '20000000')
    setl('density contrast threshold for centers', f'{d1}')
    setl('density contrast threshold for the edges', f'{d2}')
    setl('density gradient', f'{g}')
    setl('velocity divergence threshold', '0.')
    setl('min void radius (in Mpc)', f'{rmin}')
    setl('min void radius to look', f'{rmin}')
    setl('type of data', '1')
    setl('IF SURVEY', '0')
    setl('maximum number of particles', f'{N+10}')
    setl('particle velocity is available', '0' if v is None else '1')
    setl('Number of nearest', f'{k}')
    open(d + '/config/voids.dat', 'w').write('\n'.join(c))
    r = subprocess.run(
        [
            'bash',
            '-c',
            f'ulimit -s unlimited; export OMP_NUM_THREADS=2 OMP_STACKSIZE=500m; cd {d}; {B}/AVISM/avism.x',
        ],
        capture_output=True,
        text=True,
    )
    fs = [os.path.join(p, q) for p, _, qq in os.walk(d) for q in qq if q.startswith('voids0')]
    if not fs:
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-600:] + str(os.listdir(d)))
    sys.path.insert(0, ROOT + '/finders/AVISM/tools')
    ls = open(fs[0]).read().split('\n')
    nv = int(ls[1].split()[2])
    a = np.array([[float(q) for q in l.split()] for l in ls[2 : 2 + nv]])
    shutil.rmtree(d)
    return np.c_[((a[:, 1:4] + Lb / 2) * h) % L, a[:, 8] * h, a[:, 9], ((a[:, 4:7] + Lb / 2) * h) % L]


import numba as nb


def cic(x, L, n):
    @nb.njit
    def go(x, n, s):
        d = np.zeros((n, n, n))
        for q in range(len(x)):
            X = x[q, 0] * s - 0.5
            Y = x[q, 1] * s - 0.5
            Z = x[q, 2] * s - 0.5
            i = int(np.floor(X))
            j = int(np.floor(Y))
            k = int(np.floor(Z))
            a = X - i
            b = Y - j
            c = Z - k
            for e in range(2):
                for f in range(2):
                    for g in range(2):
                        d[(i + e) % n, (j + f) % n, (k + g) % n] += (
                            (a if e else 1 - a) * (b if f else 1 - b) * (c if g else 1 - c)
                        )
        return d

    return go(x, n, n / L)


def ksm(d, L, sig, kind='gauss'):
    n = d.shape[0]
    k = np.fft.fftfreq(n, L / n) * 2 * np.pi
    kz = np.fft.rfftfreq(n, L / n) * 2 * np.pi
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    if kind == 'gauss':
        W = np.exp(-0.5 * k2 * sig**2)
    else:
        q = np.sqrt(k2) * sig
        q[0, 0, 0] = 1
        W = 3 * (np.sin(q) - q * np.cos(q)) / q**3
        W[0, 0, 0] = 1
    import scipy.fft as sf

    return sf.irfftn(sf.rfftn(d, workers=2) * W, s=d.shape, workers=2)


@nb.njit
def _ws(f):
    n = f.shape[0]
    N = n * n * n
    p = np.empty(N, np.int64)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                b = f[i, j, k]
                w = (i * n + j) * n + k
                m = w
                for a in range(-1, 2):
                    for c in range(-1, 2):
                        for e in range(-1, 2):
                            q = f[(i + a) % n, (j + c) % n, (k + e) % n]
                            if q < b:
                                b = q
                                m = (((i + a) % n) * n + (j + c) % n) * n + (k + e) % n
                p[w] = m
    for q in range(N):
        r = q
        while p[r] != r:
            r = p[r]
        s = q
        while p[s] != r:
            t = p[s]
            p[s] = r
            s = t
    return p


def swater(x, L, sig=1.0, full=False, delta=None):
    """my baseline: Gaussian-smoothed galaxy density (sigma = sig x mean separation), 26-neighbour watershed; void=basin core below mean"""
    mps = L / len(x) ** (1 / 3)
    n = int(np.ceil(L / (mps / 2 ** (1 / 3))))
    n += n % 2
    d = delta if delta is not None else ksm(cic(x, L, n) * n**3 / len(x) - 1, L, sig * mps)
    n = d.shape[0]
    p = _ws(d)
    r, inv, ct = np.unique(p, return_inverse=True, return_counts=True)
    core = np.bincount(inv, (d.ravel() < 0).astype(float))
    v = (L / n) ** 3
    # sub-cell centre by weighting neighbours like BitVF is skipped: quadratic fit per axis
    i, j, k = r // (n * n), (r // n) % n, r % n
    c = np.stack([i, j, k], 1).astype(float)
    for a in range(3):
        o = [0, 0, 0]
        o[a] = 1
        fp = d[(i + o[0]) % n, (j + o[1]) % n, (k + o[2]) % n]
        fm = d[(i - o[0]) % n, (j - o[1]) % n, (k - o[2]) % n]
        f0 = d[i, j, k]
        c[:, a] += np.clip(0.5 * (fm - fp) / (fm + fp - 2 * f0), -0.5, 0.5)
    m = d.ravel()[r]
    o = m < 0
    return np.c_[
        ((c + 0.5) * L / n) % L, (3 * core * v / 4 / np.pi) ** (1 / 3), m, (3 * ct * v / 4 / np.pi) ** (1 / 3)
    ][o]


def bitvf(x, L, nrec=8, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        r = bitvf_(x, L, nrec=nrec, **kw)
    v = r.voids.voids
    return np.c_[
        np.asarray(v.centre),
        np.asarray(v.radius),
        np.asarray(v.delta_av),
        np.asarray(v.radius_ext),
        np.asarray(v.delta_2mps),
    ]


@nb.njit
def disjoint(a, L, nmax):
    """greedy largest-first selection of non-overlapping spheres; a sorted by R desc"""
    out = []
    for q in range(len(a)):
        ok = True
        for s in out:
            d2 = 0.0
            for c in range(3):
                t = abs(a[q, c] - a[s, c])
                t = min(t, L - t)
                d2 += t * t
            if d2 < (a[q, 3] + a[s, 3]) ** 2:
                ok = False
                break
        if ok:
            out.append(q)
            if len(out) >= nmax:
                break
    return np.array(out)


def dived(x, L):
    a = dive(x, L, rcut=16.0)
    a = a[np.argsort(-a[:, 3])]
    i = disjoint(a, L, 4000)
    b = a[i]
    return np.c_[b, -b[:, 3]]


def voidfinder(x, L, tag="vf", hg=10.0):
    """VAST VoidFinder, periodic mode, all its defaults; maximal spheres, plus effective radius of the full void"""
    from vast.voidfinder import find_voids
    from vast.voidfinder.voidfinder import wall_field_separation
    from astropy.table import Table
    from astropy.io import fits

    d = f'{W}/vf_{tag}/'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with contextlib.redirect_stdout(io.StringIO()):
        w, f = wall_field_separation(x, verbose=0)[:2]
        find_voids(
            w,
            't',
            d,
            mask_type='periodic',
            xyz_limits=np.array([[0.0, 0, 0], [L, L, L]]),
            grid_origin=np.array([0.0, 0, 0]),
            hole_grid_edge_length=hg,
            min_maximal_radius=10.0,
            num_cpus=2,
            verbose=0,
            save_missing_galaxies=False,
            SOCKET_PATH=d + 's.sock',
        )
    fs = [q for q in os.listdir(d) if q.endswith('.fits')]
    h = fits.open(d + fs[0])
    t = Table(h['MAXIMALS'].data)
    c = {q.lower(): q for q in t.colnames}
    return np.c_[
        np.asarray(t[c['x']]) % L,
        np.asarray(t[c['y']]) % L,
        np.asarray(t[c['z']]) % L,
        np.asarray(t[c['radius']]),
        -np.asarray(t[c['radius']]),
    ].astype('f8')
