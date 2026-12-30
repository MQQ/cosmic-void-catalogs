from root import *
from met import *
from fnd import cic
import scipy.fft as sf

n = 256
r = np.memmap(H + 'S2_rho.f32', 'f4', 'r', shape=(512,) * 3)
d = np.zeros((n,) * 3, 'f4')
for i in range(n):
    s = r[2 * i] + r[2 * i + 1]
    d[i] = s[::2, ::2] + s[1::2, ::2] + s[::2, 1::2] + s[1::2, 1::2]
dm_ = sf.rfftn(d / d.mean() - 1)
k = np.fft.fftfreq(n, 1 / n)
kz = np.fft.rfftfreq(n, 1 / n)
K = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz**2) * 2 * np.pi / L
for g in ('S2_g1', 'H2_g1', 'Q2_g1'):
    x = gal(*g.split('_'))[:, :3] % L
    y = sf.rfftn(cic(x, L, n) / (len(x) / n**3) - 1)
    print(
        g,
        len(x),
        'b(k)=',
        [
            round(
                float(
                    (y * dm_.conj()).real[(K > a) & (K < b)].sum()
                    / (np.abs(dm_) ** 2)[(K > a) & (K < b)].sum()
                ),
                2,
            )
            for a, b in ((0.01, 0.05), (0.05, 0.1), (0.1, 0.2))
        ],
    )
