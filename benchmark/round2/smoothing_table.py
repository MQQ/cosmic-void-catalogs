"""Smoothing-scale scan: found again, truly empty, stacking power against the smoothing length."""

from lists_table import *

g = sys.argv[1]
files = sorted(glob.glob(O + f'*_{g}s.npz'))
z = np.load(files[0])
names = [n[:-3] for n in z.files if n.endswith('|r1')]
print(len(files), 'universes', names)
for sp in ('r', 'z'):
    T = table(files, sp, names)
    print({'r': 'REAL SPACE', 'z': 'REDSHIFT SPACE'}[sp])
    print(
        '%-8s %7s | %-27s | %-27s | %-26s'
        % (
            'scale',
            'voids',
            'own radius: again, empty',
            'common score: again, empty',
            'stacking: equal, best 2000, weighted',
        )
    )
    for n, v in T.items():
        m = v.mean(0)
        e = v.std(0) / max(1, len(v) - 1) ** 0.5
        print(
            '%-8s %7.0f | %.3f(%2.0f) %.3f(%2.0f)          | %.3f(%2.0f) %.3f(%2.0f)          | %.3f %.3f %.3f(%2.0f)'
            % (
                n,
                m[7],
                m[0],
                1e3 * e[0],
                m[1],
                1e3 * e[1],
                m[2],
                1e3 * e[2],
                m[3],
                1e3 * e[3],
                m[4],
                m[5],
                m[6],
                1e3 * e[6],
            )
        )
