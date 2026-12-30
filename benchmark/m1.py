from root import *
from met import *

fs = sys.argv[1:] or ['vide', 'videC', 'voxel', 'voxelB', 'swater', 'exodus', 'versus']
N = 1000
G = {k: gal(*k.split('_')) for k in ['S1_g1', 'S1_g2', 'S1_g5', 'S2_g1', 'S2_g3']}


def count(x, c, r):
    return (
        np.array([len(q) for q in T(x[:, :3] % L, boxsize=L).query_ball_point(c[:, :3], r)])
        / (len(x) / L**3 * 4 / 3 * np.pi * r**3)
        - 1
    )


rng = np.random.default_rng(1)
rnd = rng.random((200000, 3)) * L
print(
    '%-8s %6s | %5s %5s %5s | %5s | %6s %6s | %6s %6s %6s | %5s %5s | %s'
    % (
        'finder',
        'Rcut',
        'rep',
        'repS2',
        'r2z',
        'offs',
        'dm20',
        'pct20',
        'dgown',
        'dgind',
        'keep',
        'dmR',
        'Pois',
        'swap',
    )
)
for f in fs:
    A = cat(f, 'S1g1r', N)
    if A is None:
        continue
    o = []
    B = cat(f, 'S1g2r', 2 * N)
    m = lambda a, b: match(a, b, 15.0).mean() if b is not None and a is not None else np.nan
    rep = np.mean([m(A, cat(f, f'S1g{k}r', 2 * N)) for k in (2, 3, 4) if cat(f, f'S1g{k}r') is not None])
    s2 = m(cat(f, 'S2g1r', N), cat(f, 'S2g2r', 2 * N))
    rz = m(A, cat(f, 'S1g1z', 2 * N))
    d20 = at(dm('S1', 20), A)
    d0 = at(dm('S1', 20), rnd)
    own = count(G['S1_g1'], A, 20.0)
    ind = count(G['S1_g5'], A, 20.0)
    P = cat(f, 'P1')
    pc = (P[:, 3] >= A[-1, 3]).sum() if P is not None else np.nan
    s = cat(f, 'S1g1s', 2 * N)
    sw = m(np.c_[np.roll(A[:, :3], 1, axis=1), A[:, 3]], s)
    # own radius matter contrast
    dR = np.nan
    print(
        '%-8s %6.1f | %5.2f %5.2f %5.2f | %5.1f | %6.3f %6.1f | %6.2f %6.2f %6.2f | %5.2f %5s | %.3f'
        % (
            f,
            A[-1, 3],
            rep,
            s2,
            rz,
            0,
            d20.mean(),
            100 * np.mean([(d0 < v).mean() for v in d20]),
            own.mean(),
            ind.mean(),
            ind.mean() / own.mean(),
            dR,
            pc,
            sw,
        )
    )
print('random', d0.mean(), d0.std())
