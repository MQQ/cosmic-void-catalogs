"""Which way round does VIDE 2.0 want its weights? Galaxies removed at random by up to 88 per cent in parts of the sky;
the voids are compared with those of the same patch without removal. vide_weights.py <universe>"""

import sys
from edge import *

if __name__ == '__main__':
    u = sys.argv[1]
    m = footprint('patchy')
    x0, _ = lib.galaxies(UNI + '%s_g1.f32' % u, 2, 0.0)
    X = copies(x0)[0]
    w = comp(X, m)
    full = X[w > 0]
    rng = np.random.default_rng(1)
    keep = rng.random(len(X)) < w
    x, c = X[keep], w[keep]
    ref = run_vide(full, m, u + 'wref')
    print('reference', len(ref['R']), 'voids; completeness from', c.min(), 'to', c.max(), flush=True)
    for nm, wt in (
        ('no weights', None),
        ('volume x completeness (weight file = 1/w)', c),
        ('volume / completeness (weight file = w)', 1 / c),
    ):
        v = run_vide(x, m, u + 'wt', wt)
        lo = comp(v['pos'], m) < 0.8
        a = near(v['pos'], ref['pos'], 15)
        print(
            '%-44s %5d voids, right within 15 Mpc/h %.3f; where completeness is below 0.8: %5d voids, right %.3f; void density there / elsewhere %.2f'
            % (
                nm,
                len(a),
                a.mean(),
                lo.sum(),
                a[lo].mean(),
                (lo.sum() / (comp(X, m)[keep] < 0.8).sum()) / ((~lo).sum() / (c >= 0.8).sum()),
            ),
            flush=True,
        )
    lo = comp(ref['pos'], m) < 0.8
    print(
        'reference: void density where completeness is below 0.8, per kept galaxy, against elsewhere %.2f'
        % ((lo.sum() / (c < 0.8).sum()) / ((~lo).sum() / (c >= 0.8).sum()))
    )
