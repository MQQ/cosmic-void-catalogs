"""The matter of one AbacusSummit box on a grid, from the public 3% sample of its particles (75 GB, streamed file by file and never kept).

    python matter.py 0 0.800 /data [workers] [cells a side]        ->  /data/matter/ph000_z0.800.npz: delta (matter contrast) and v (velocity / aH, in Mpc/h: the shift that redshift space adds along the line of sight)

Box of 2000 Mpc/h, 400 cells a side, or 800 for the dense samples nearby (the velocities always 400). Cell i of 400 covers x = 5i to 5i + 5 in the simulation's own coordinates, taken modulo 2000.
Stored with half precision: 0.1% of each value.
Needs abacusutils, in its own environment on our Amazon disk (/data/voids/abacus)."""

import os
import sys
import subprocess
import time
import numpy as np
import numba as nb
from concurrent.futures import ProcessPoolExecutor

URL = 'https://data.desi.lbl.gov/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph%03d/halos/z%s/%s/%s_%03d.asdf'
BOX, N, M = 2000.0, 400, int((sys.argv[5:] + ['400'])[0])


@nb.njit(nogil=True, cache=False)
def _bin(q, n, p, m):
    """q: AbacusSummit's packed integers, 20 bits of position and 12 of velocity. n: particles on the fine grid, p: their velocities on the grid of 400, with their number in p[3]"""
    c = m / 1e6
    s = 6000.0 / 2048
    f = m // N
    for i in range(q.shape[0]):
        a = int(np.floor((q[i, 0] >> 12) * c)) % m
        b = int(np.floor((q[i, 1] >> 12) * c)) % m
        d = int(np.floor((q[i, 2] >> 12) * c)) % m
        n[a, b, d] += 1
        a //= f
        b //= f
        d //= f
        p[3, a, b, d] += 1
        for k in range(3):
            p[k, a, b, d] += ((q[i, k] & 0xFFF) - 2048) * s


def one(job):
    import asdf
    import abacusnbody.data.asdf  # the second one teaches asdf the compression

    ph, z, kind, i, tmp = job
    f = '%s/%s_%03d_%03d.asdf' % (tmp, kind, ph, i)
    n = np.zeros((M, M, M), 'f4')
    p = np.zeros((4, N, N, N), 'f4')
    for attempt in range(12):
        if (
            subprocess.run(
                [
                    'aria2c',
                    '-q',
                    '-x',
                    '2',
                    '-s',
                    '2',
                    '-k',
                    '16M',
                    '--file-allocation=none',
                    '--allow-overwrite=true',
                    '-d',
                    tmp,
                    '-o',
                    os.path.basename(f),
                    URL % (ph, z, kind, kind, i),
                ]
            ).returncode
            == 0
        ):
            break
        time.sleep(30 * (attempt + 1))
    else:
        raise RuntimeError('no download: ' + URL % (ph, z, kind, kind, i))
    with asdf.open(f, lazy_load=True, memmap=False) as a:
        h = dict(a['header'])
        q = np.asarray(a['data']['rvint'][:]).reshape(-1, 3)
    if abs(h['Redshift'] - float(z)) > 0.02:
        raise RuntimeError('%s is from z = %s, not %s' % (f, h['Redshift'], z))
    os.remove(f)
    _bin(q, n, p, M)
    k = np.flatnonzero(n)
    j = np.flatnonzero(p[3])
    return (
        kind,
        i,
        len(q),
        k,
        n.ravel()[k],
        j,
        p.reshape(4, -1)[:, j],
        {
            a: h[a]
            for a in ('BoxSize', 'VelZSpace_to_kms', 'Redshift', 'H0', 'Omega_M', 'ScaleFactor')
            if a in h
        },
    )


if __name__ == '__main__':
    ph, z, folder = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    w = int((sys.argv[4:] + ['4'])[0])
    tmp = '/dev/shm/matter_ph%03d_z%s_%d' % (ph, z, os.getpid())
    os.makedirs(tmp)
    os.makedirs(folder + '/matter', exist_ok=True)
    t = time.time()
    n = np.zeros(M**3, 'f8')
    p = np.zeros((4, N**3), 'f8')
    tot = 0
    with ProcessPoolExecutor(w) as ex:
        for kind, i, m, k, a, j, b, h in ex.map(
            one, [(ph, z, kind, i, tmp) for i in range(34) for kind in ('field_rv_A', 'halo_rv_A')]
        ):
            n[k] += a
            p[:, j] += b
            tot += m
            h0 = h if i == 0 else h0
    h = h0
    q = p[3]
    p = p[:3]
    zz = float(z)
    E = np.sqrt(h['Omega_M'] * (1 + zz) ** 3 + 1 - h['Omega_M'])
    v = p / np.maximum(q, 1) * (1 + zz) / (100 * E)  # km/s -> comoving Mpc/h
    f = folder + '/matter/ph%03d_z%s' % (ph, z)
    np.savez(
        f + '.tmp.npz',
        delta=(n / n.mean() - 1).reshape(M, M, M).astype('f2'),
        v=v.reshape(3, N, N, N).astype('f2'),
    )
    os.rename(f + '.tmp.npz', f + '.npz')
    os.rmdir(tmp)
    print(
        '%.4e particles, %.1f per cell, contrast from %.2f to %.0f, rms velocity along each axis %s Mpc/h, %.0f s'
        % (
            tot,
            n.mean(),
            (n / n.mean() - 1).min(),
            (n / n.mean() - 1).max(),
            np.sqrt((p**2 / np.maximum(q, 1)).sum(1) / q.sum()).round(2) * (1 + zz) / (100 * E),
            time.time() - t,
        )
    )
