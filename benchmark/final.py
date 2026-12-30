"""One table for the doc. Every finder's 1,000 largest voids per box, by its own radius."""

from root import *
from met import *

N = 1000
rn = np.random.default_rng(1).random((200000, 3)) * L
thr = {p: np.quantile(at(dm(p, 20), rn), 0.10) for p in ('S1', 'S2')}
VAR.update({'videC': (6, 3)})
print(
    '%-9s %6s %5s | %-22s | %-12s | %-9s | %-9s'
    % ('finder', 'voids', 'R1000', 'found again (pairs)', 'truly empty', 'real->z', 'noise>cut')
)
for f in sys.argv[1:] or [
    'vide',
    'videC',
    'voxel',
    'swater',
    'bitvf',
    'exodus',
    'versus',
    'avismv',
    'avism',
    'dived',
    'voidfinder',
]:
    r = []
    t = []
    z = []
    for a, b in (('S1g1', 'S1g2'), ('S1g1', 'S1g3'), ('S1g1', 'S1g4'), ('S2g1', 'S2g2')):
        A, B = cat(f, a + 'r', N), cat(f, b + 'r', 2 * N)
        if A is not None and B is not None:
            r.append(match(A, B, 15.0).mean())
    for p in ('S1', 'S2'):
        A = cat(f, p + 'g1r', N)
        if A is not None:
            t.append((at(dm(p, 20), A) < thr[p]).mean())
        Z = cat(f, p + 'g1z', 2 * N)
        if A is not None and Z is not None:
            z.append(match(A, Z, 15.0).mean())
    a = cat(f, 'S1g1r')
    if a is None:
        continue
    P = cat(f, 'P1')
    nz = (P[:, 3] >= a[min(N, len(a)) - 1, 3]).sum() if P is not None else -1
    print(
        '%-9s %6d %5.1f | %.3f [%s] | %.3f [%s] | %s | %d'
        % (
            f,
            len(a),
            a[min(N, len(a)) - 1, 3],
            np.mean(r) if r else np.nan,
            ' '.join('%.2f' % q for q in r),
            np.mean(t),
            ' '.join('%.2f' % q for q in t),
            ' '.join('%.2f' % q for q in z),
            nz,
        )
    )
