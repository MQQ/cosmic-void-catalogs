from root import *
from met import *
from e2lib import *

# ideal bound: deepest true matter minima
for p in ('S1', 'S2'):
    f = dm(p, 20)
    a = swater(np.zeros((536154, 3)), L, delta=f.astype('f8'))
    a = a[np.argsort(a[:, 4], kind='stable')]
    tru = a[:1000]
    print(p, 'true minima N', len(a), 'top1000 dm20 mean %.3f, cut %.3f' % (tru[:, 4].mean(), tru[-1, 4]))
    np.save(f'w/true20_{p}.npy', a)
    g = gal(p, 'g1')[:, :3] % L
    for t in (20, 25, 30):
        b = swater(g, L, delta=wf(g, t)[0])
        b = b[np.argsort(b[:, 4], kind='stable')][:1000]
        print(
            '   WFtop%d: fraction of 1000 deepest true minima with a galaxy-found void (top1000) within 15: %.2f; within top2000 true: %.2f'
            % (t, match(tru, b, 15.0).mean(), match(b, a[:2000], 15.0).mean())
        )
