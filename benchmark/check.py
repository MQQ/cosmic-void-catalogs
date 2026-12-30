"""Quick check after the install script: run every installed finder on one small box of random points. About 90 seconds.
The points have no structure, so VERSUS should find no voids, or hardly any. The others all find noise.
On a Mac only the first four and bitvf are installed, so the others report FAILED."""

from fnd import *

if __name__ == '__main__':  # pyVIDE starts worker processes, which import this file again on a Mac
    L = 400.0
    x = np.random.default_rng(1).random((32000, 3)) * L
    for name, kw in (
        ('swater', {}),
        ('exodus', {}),
        ('voxel', {}),
        ('vide', {}),
        ('dived', {}),
        ('bitvf', {}),
        ('avism', {'n': 96}),
        ('voidfinder', {}),
        ('versus', {}),
    ):
        t = time.time()
        try:
            n = len(globals()[name](x, L, **kw))
            print(f'{name:11s} ok      {n:5d} voids  {time.time() - t:5.1f} s', flush=True)
        except Exception as e:
            print(f'{name:11s} FAILED  {type(e).__name__}: {str(e)[-160:]}', flush=True)
