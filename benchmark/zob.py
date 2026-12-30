"""Original ZOBOV (REVOLVER's copy of the C code) on a periodic box, keeping the raw list with the full-hierarchy density contrast and Poisson probability."""

from root import *
import time
from met import *
from fnd import uniq, W, B, PY
import subprocess
import shutil


def raw(x, tag, div=2):
    d = f'{W}/zob_{tag}/'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    x = uniq(x, L)
    np.save(d + 't.npy', x)
    open(d + 'p.py', 'w').write(
        f"handle='h{tag}'\noutput_folder='{d}'\ndo_recon=False\ntracer_file='{d}t.npy'\ntracer_file_type=2\nis_box=True\nbox_length={L}\nrun_voxelvoids=False\nrun_zobov=True\nuse_barycentres=False\nzobov_box_div={div}\nzobov_buffer=0.08\nnthreads=1\n"
    )
    t = time.time()
    r = subprocess.run(
        [PY, '-W', 'ignore', 'revolver.py', '--par', d + 'p.py'],
        cwd=B + '/Revolver',
        capture_output=True,
        text=True,
    )
    print(
        'time %.0f' % (time.time() - t),
        os.listdir(d),
        os.listdir(d + 'rawZOBOV') if os.path.exists(d + 'rawZOBOV') else '',
    )
    print(r.stdout[-700:], r.stderr[-500:])
    return d


if __name__ == '__main__':
    for p in sys.argv[1:]:
        d = raw(gal(p, 'g1')[:, :3] % L, p)
