"""Does lib.py return the same voids as REVOLVER, VIDE 2.0 and the original ZOBOV? One box of red galaxies, about 4 minutes. same_voids.py [universe]"""

import sys
import os
import glob
import time
import shutil
import subprocess
import contextlib
import io
import numpy as np
from paths import *
import lib
from scipy.spatial import cKDTree

L = 1024.0
Ls = np.array([L] * 3)


def vide2(x, d, threads=4):
    """VIDE 2.0 on a periodic box, through its text format for simulations"""
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with open(d + '/box_z0.0.dat', 'w') as f:
        f.write(f'{L}\n0.31\n0.68\n0.0\n{len(x)}\n')
        np.savetxt(f, np.c_[np.arange(len(x)), x, np.zeros((len(x), 4))], fmt='%d %.6f %.6f %.6f %g %g %g %g')
    t = open(VIDE + '/examples/simulation/example_simulation.py').read()
    for a, b in {
        'numThreads = 2': f'numThreads = {threads}',
        'example_simulation_NNNN.dat': 'box_NNNN.dat',
        'example_simulation': 'box',
        'lbox = 999.983': f'lbox = {L}',
        'omegaM = 0.2847979853038958': 'omegaM = 0.31',
        'numPart = 1024*1024*1024': f'numPart = {len(x)}',
    }.items():
        assert a in t, a
        t = t.replace(a, b)
    open(d + '/box.py', 'w').write(t)
    env = dict(os.environ, PATH=BIN + ':' + os.environ['PATH'], OMP_NUM_THREADS=str(threads))
    with open(d + '/run.log', 'w') as g:
        subprocess.run(
            [BIN + '/prepare_simulation', '--all', '--parm', 'box.py'],
            cwd=d,
            env=env,
            stdout=g,
            stderr=g,
            check=True,
        )
        t0 = time.time()
        subprocess.run(
            [BIN + '/vide', glob.glob(d + '/box/*.py')[0]], cwd=d, env=env, stdout=g, stderr=g, check=True
        )
    from vide.util.catalog_util import loadVoidCatalog

    with contextlib.redirect_stdout(io.StringIO()):
        v = loadVoidCatalog(glob.glob(d + '/outputs/*/sample_*')[0]).voids
    return np.array(v['macrocenter'], float), np.array(v['radius'], float), time.time() - t0


def cmp(nm, A, RA, C, RC):
    d, j = cKDTree(np.mod(C, L), boxsize=L).query(np.mod(A, L))
    m = d < 0.5
    print(
        f'{nm}: {len(A)} against {len(C)} voids. Centres within 0.01 / 0.5 / 3 Mpc/h: '
        + ' / '.join('%.4f' % (d < q).mean() for q in (0.01, 0.5, 3))
        + '. Radius ratio of the matches: median %.5f, spread %.5f'
        % (np.median(RA[m] / RC[j[m]]), np.std(RA[m] / RC[j[m]])),
        flush=True,
    )


def contrast(x):
    """ZOBOV's density contrast, which the 2 sigma cut in spaces.py needs, against the original code in REVOLVER's Voronoi route"""
    d = os.path.join(WORK, 'same', 'zobov') + '/'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    np.save(d + 't.npy', np.asarray(x, float))
    open(d + 'p.py', 'w').write(
        f"handle='h'\noutput_folder='{d}'\ndo_recon=False\ntracer_file='{d}t.npy'\ntracer_file_type=2\nis_box=True\nbox_length={L}\nrun_voxelvoids=False\nrun_zobov=True\nuse_barycentres=False\nzobov_box_div=2\nzobov_buffer=0.08\n"
    )
    subprocess.run(
        [sys.executable, '-W', 'ignore', 'revolver.py', '--par', d + 'p.py'],
        cwd=REVOLVER,
        capture_output=True,
        check=True,
    )
    a = np.loadtxt(d + 'rawZOBOV/h.txt', skiprows=2)
    a = a[np.argsort(a[:, 3])]
    v = lib.vide(x, Ls, ridge=True)
    j = np.clip(np.searchsorted(a[:, 3], v['dcore']), 1, len(a) - 1)
    j -= abs(a[j - 1, 3] - v['dcore']) < abs(a[j, 3] - v['dcore'])
    r = v['ridge']  # match by the density of the core
    p = np.exp(-5.12 * (r - 1) - 0.8 * (r - 1) ** 2.8)
    k = (v['R'] > 30) & (v['R'] < 100) & (v['dcore'] < 0.5)
    A, B = k & (p < 0.0455), k & (a[j, 10] < 0.0455)
    print(
        'ZOBOV density contrast, against lib.vide: equal within 0.1%% for %.4f of the voids. With the cuts of arXiv:1602.06306: %d voids by ZOBOV, %d by lib.vide, %d in both'
        % (np.mean(abs(r / a[j, 9] - 1)[np.isfinite(r)] < 1e-3), B.sum(), A.sum(), (A & B).sum())
    )


if __name__ == '__main__':
    u = sys.argv[1] if len(sys.argv) > 1 else 'U101'
    x, _ = lib.galaxies(UNI + u + '_g1.f32', 2, 0.0)
    print(len(x), 'galaxies')
    lib.gridws(x[:20000], Ls)
    t = time.time()
    g, _ = lib.gridws(x, Ls, node=True)
    t1 = time.time() - t
    t = time.time()
    v = lib.vide(x, Ls)
    t2 = time.time() - t
    C, R, s = vide2(x, os.path.join(WORK, 'same', 'vide'))
    cmp('VIDE 2.0, against lib.vide', C, R, v['macro'], v['R'])
    print('seconds: VIDE 2.0 %.1f on 4 cores, lib.vide %.1f on one' % (s, t2))
    sys.path.insert(0, os.path.dirname(HERE))
    import fnd

    t = time.time()
    r = fnd.voxel(x, L)
    cmp('REVOLVER grid route, against lib.gridws', r[:, :3], r[:, 3], g['vox'], g['R'])
    print('seconds: REVOLVER %.1f, lib.gridws %.1f' % (time.time() - t, t1))
    contrast(lib.galaxies(UNI + u + '_g1.f32', 2, 1.0)[0])
