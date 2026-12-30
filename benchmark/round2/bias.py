# large-scale bias of the samples of one universe, against its matter field
import sys
import numpy as np
import lib

pre = sys.argv[1]
d = np.load(pre + '_d4.npy').astype('f8').reshape(128, 2, 128, 2, 128, 2).mean((1, 3, 5))
Ls = np.array([1024.0] * 3)
k = np.sqrt(lib.ksq((128,) * 3, Ls))
m = (k > 0.02) & (k < 0.08)
M = np.fft.rfftn(d)
for g in sys.argv[2:]:
    for F in (0.0, 1.0):
        x, _ = lib.galaxies(f'{pre}_{g}.f32', 2, F)
        G = np.fft.rfftn(lib.contrast(x, Ls, (128,) * 3))
        print(
            g,
            'real' if F == 0 else 'redshift space',
            len(x),
            'bias',
            round(float((G * M.conj()).real[m].sum() / (abs(M) ** 2)[m].sum()), 3),
        )
