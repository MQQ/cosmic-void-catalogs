"""How empty is a void centre? depends on the radius of the sphere it is measured in."""

from root import *
from met import *

rng = np.random.default_rng(1)
rnd = rng.random((200000, 3)) * L
r = np.memmap(H + 'S1_rho.f32', 'f4', 'r', shape=(512,) * 3)
d = np.zeros((256,) * 3, 'f4')
for i in range(256):
    s = r[2 * i] + r[2 * i + 1]
    d[i] = (s[::2, ::2] + s[1::2, ::2] + s[::2, 1::2] + s[1::2, 1::2]) / 8
d = d / d.mean() - 1
C = {
    'deepest 1000 true minima (20 Mpc/h)': np.load('w/true20_S1.npy')[:1000],
    'VIDE circumcentre, all': cat('videC', 'S1g1r'),
    'VIDE circumcentre, largest 1000': cat('videC', 'S1g1r', 1000),
    'VIDE barycentre, all': cat('vide', 'S1g1r'),
    'voxel largest 1000': cat('voxel', 'S1g1r', 1000),
    'random points': rnd[:20000],
}
import scipy.fft as F

k = np.fft.fftfreq(256, L / 256) * 2 * np.pi
kz = np.fft.rfftfreq(256, L / 256) * 2 * np.pi
K = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz**2)
D = F.rfftn(d, workers=2)
from scipy.ndimage import map_coordinates

for R in (4, 8, 12, 20, 30, 40):
    q = K * R
    q[0, 0, 0] = 1
    W = 3 * (np.sin(q) - q * np.cos(q)) / q**3
    W[0, 0, 0] = 1
    f = F.irfftn(D * W, s=(256,) * 3, workers=2)
    print(
        f'R={R:2d} sigma={f.std():.2f} volume below -0.5: {(f<-.5).mean():.2f}, below -0.8: {(f<-.8).mean():.2f} |',
        ' | '.join(
            f'{n}: {map_coordinates(f,((c[:,:3]%L)/4-.5).T,order=1,mode="grid-wrap").mean():.2f}'
            for n, c in C.items()
        ),
        flush=True,
    )
