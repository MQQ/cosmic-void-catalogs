# keep only what the tests need from one universe: the matter contrast on 4 Mpc/h cells
import sys
import numpy as np

pre = sys.argv[1]
r = np.memmap(pre + '_rho.f32', 'f4', 'r', shape=(512,) * 3)
d = np.zeros((256,) * 3, 'f4')
for i in range(256):
    s = np.asarray(r[2 * i], 'f8') + r[2 * i + 1]
    d[i] = (s[::2, ::2] + s[1::2, ::2] + s[::2, 1::2] + s[1::2, 1::2]) / 8
np.save(pre + '_d4.npy', d / d.mean() - 1)
