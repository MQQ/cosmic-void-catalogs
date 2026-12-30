import sys
from survey import *
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs(W, exist_ok=True)
fig, ax = plt.subplots(2, 1, figsize=(9, 10))
for a, k in zip(ax, ('full', 'patchy')):
    m = footprint(k)
    b = (abs(RA) < 30.5) & (abs(DE) < 20.5)
    a.scatter(RA[b], DE[b], c=m[b], s=1.2, cmap='viridis')
    area = (m > 0).sum() * hp.nside2pixarea(NS, True)
    a.set_title(f'{k}: {area:.0f} sq deg, mean completeness {m[m > 0].mean():.2f}')
    x, y = mock('U101', 'g1', m, k == 'patchy')
    print(
        k,
        'area',
        round(area),
        'mean completeness',
        m[m > 0].mean().round(3),
        'galaxies',
        len(x),
        'randoms',
        len(y),
        'density',
        len(x) / (area * (np.pi / 180) ** 2 * (RMAX**3 - RMIN**3) / 3),
    )
plt.savefig(W + 'foot.png', dpi=70, bbox_inches='tight')
