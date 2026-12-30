"""Same galaxies, grid moved by half a cell. How many voids stay?"""

from root import *
import time
from met import *
import fnd

x = gal('S1', 'g1')[:, :3] % L
sh = np.array([2.0, 2.0, 2.0])
for f in sys.argv[1:]:
    a = ld(f, 'S1g1r')
    b = getattr(fnd, f)((x + sh) % L, L)
    b[:, :3] = (b[:, :3] - sh) % L
    A = a[np.argsort(-a[:, 3])][:1000]
    d, i = T(b[:, :3] % L, boxsize=L).query(A[:, :3] % L)
    print(
        f,
        len(a),
        len(b),
        'top1000: within 4 %.2f, within 8 %.2f, within 15 %.2f; R ratio 16-84%%: %.2f-%.2f'
        % (
            (d < 4).mean(),
            (d < 8).mean(),
            (d < 15).mean(),
            *np.quantile(b[i[d < 8], 3] / A[d < 8, 3], [0.16, 0.84]),
        ),
        flush=True,
    )
