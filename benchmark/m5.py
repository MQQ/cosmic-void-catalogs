"""The 2-sigma ZOBOV significance cut (as in the 2017 catalog) with the original code: does it pick truly empty places?"""

from root import *
from met import *
from fnd import cic, ksm
from scipy.ndimage import map_coordinates
from sklearn.metrics import roc_auc_score as AUC

n = 160
rng = np.random.default_rng(3)
rnd = rng.random((200000, 3)) * L


def load(p):
    r = np.loadtxt(f'w/zob_{p}/rawZOBOV/h{p}.txt', skiprows=2)
    c = np.loadtxt(f'w/zob_{p}/zobov-Voids_cat.txt')
    ix = {int(q): i for i, q in enumerate(r[:, 0])}
    j = np.array([ix[int(q)] for q in c[:, 0]])
    return c, r[j]


for p in sys.argv[1:] or ('S1',):
    c, r = load(p)
    cen = c[:, 1:4] % L
    x = gal(p, 'g1')[:, :3] % L
    d = cic(x, L, n)
    d = d / d.mean() - 1
    cnt = map_coordinates(ksm(d, L, 20, 'tophat'), (cen / (L / n) - 0.5).T, order=1, mode='grid-wrap')
    t = at(dm(p, 20), cen)
    thr = np.quantile(at(dm(p, 20), rnd), 0.10)
    thr0 = 0.0
    y = t < thr
    R = c[:, 4]
    ratio = r[:, 9]
    prob = r[:, 10]
    core = r[:, 3]
    print(
        p,
        'voids',
        len(c),
        'truly empty (10%%) %.2f, below mean %.2f' % (y.mean(), (t < 0).mean()),
        '| AUC: ZOBOV contrast %.2f, radius %.2f, core density %.2f, avg dens*R %.2f, galaxy count in 20 %.2f'
        % (AUC(y, ratio), AUC(y, R), AUC(y, -core), AUC(y, -c[:, 7]), AUC(y, -cnt)),
    )
    for s, P in ((2, 0.0455), (3, 0.0027)):
        k = (prob < P) & (core < 1)
        N = k.sum()
        o = np.argsort(cnt)[:N]
        q = np.argsort(-R)[:N]
        print(
            f'   {s} sigma cut (P<{P}): keeps {N} ({N/len(c):.2f}), contrast>{ratio[k].min():.2f}; truly empty kept {y[k].mean():.2f} vs rejected {y[~k].mean():.2f}; matter in 20: {t[k].mean():.3f} vs {t[~k].mean():.3f} | same number by count: {y[o].mean():.2f} ({t[o].mean():.3f}); by radius {y[q].mean():.2f}'
        )
