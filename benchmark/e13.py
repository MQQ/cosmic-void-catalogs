"""edges in a survey-shaped cut: REVOLVER voxel (survey mode), prototype, VERSUS — recovery of full-box voids and truth of what is found, vs distance to the edge"""

from own import *
import sky
import time
from sky import *

x, y = survey('S1', 'g1', 0, 0)
rn = np.random.default_rng(1).random((200000, 3)) * L
thr = np.quantile(at(dm('S1', 20), rn), 0.10)
C = {}
a = np.loadtxt(H + 'w/rs_a/voxel-Voids_cat.txt')
C['voxel'] = (np.c_[tobox(a[:, 1], a[:, 2], a[:, 3]), a[:, 4]], cat('voxel', 'S1g1r'))
t = time.time()
F = Fld(x, y)
v = F.voids()
print('prototype %.0fs' % (time.time() - t))
C['swater'] = (v[:, :4], cat('swater', 'S1g1r'))
if not os.path.exists('w/sky_versus.npy'):
    from VERSUS import SphericalVoids
    import logging
    import contextlib
    import io

    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        V = SphericalVoids(
            data_positions=x.copy(), random_positions=y.copy(), data_cols=['X', 'Y', 'Z'], cellsize=4.0
        )
        V.run_voidfinding(None, void_delta=-0.8, void_overlap=True, void_merge=0.9, threads=2)
    np.save('w/sky_versus.npy', np.c_[np.asarray(V.position), V.radius])
C['versus'] = (np.load('w/sky_versus.npy'), cat('versus', 'S1g1r'))
for f, (v, full) in C.items():
    s = sky.inside(*tosky(full[:, :3]))
    A = full[s]
    e = edge(A[:, :3])
    q, i = T(v[:, :3]).query(A[:, :3])
    ev = edge(v[:, :3])
    y_ = at(dm('S1', 20), v) < thr
    yA = at(dm('S1', 20), A) < thr
    print(f'{f}: found {len(v)}; full-box voids inside {len(A)}')
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 50), (50, 300)):
        m = (e >= lo) & (e < hi)
        m2 = (ev >= lo) & (ev < hi)
        print(
            f'   edge {lo:3d}-{hi:3d}: full {m.sum():4d} recovered<8 {(q[m]<8).mean():.2f} Rratio {np.median(v[i[m&(q<8)],3]/A[m&(q<8),3]) if (m&(q<8)).any() else np.nan:.2f} | found {m2.sum():4d}, truly empty {y_[m2].mean() if m2.any() else np.nan:.2f} (full-box {yA[m].mean():.2f})'
        )
