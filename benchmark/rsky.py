"""run REVOLVER in survey mode on the sky mock: rsky.py tag pre g ramp zsp"""

import sys
from sky import *
import subprocess
import shutil
import time


def revolver(x, y, tag, zob=True, zw=False):
    d = f'{H}w/rs_{tag}/'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    np.save(d + 'd.npy', arr(x))
    np.save(d + 'r.npy', arr(y))
    hp.write_map(d + 'm.fits', mask, overwrite=True)
    open(d + 'p.py', 'w').write(f"""handle='h'
output_folder='{d}'
do_recon=False
omega_m=0.3111
tracer_file='{d}d.npy'
tracer_file_type=2
is_box=False
z_low_cut={zmin}
z_high_cut={zmax}
z_min={zmin}
z_max={zmax}
random_file='{d}r.npy'
random_file_type=2
run_voxelvoids=True
run_zobov={zob}
mask_file='{d}m.fits'
use_z_wts={zw}
use_syst_wts=False
use_completeness_wts=False
verbose=True
nthreads=2
""")
    t = time.time()
    r = subprocess.run(
        [sys.executable, '-W', 'ignore', 'revolver.py', '--par', d + 'p.py'],
        cwd=ROOT + '/build/Revolver',
        capture_output=True,
        text=True,
    )
    open(d + 'run.log', 'w').write(r.stdout + '\n---\n' + r.stderr)
    print('time %.0f' % (time.time() - t), sorted(os.listdir(d)))
    print(r.stdout[-1500:])
    print(r.stderr[-1500:])
    return d


if __name__ == '__main__':
    tag, p, g = sys.argv[1:4]
    ra = int(sys.argv[4])
    zs = int(sys.argv[5])
    x, y = survey(p, g, ra, zs)
    print(len(x), len(y))
    revolver(x, y, tag, zw=bool(ra))
