"""the packaged finder on the survey-shaped mock (25x25 deg, .43<z<.70): recovery vs edge distance, score on unseen universe, redshift space, 5x falling density"""

from root import *
import time
from sky import *
from voidlayer import Survey, EmptyScore, reliability
from sklearn.metrics import roc_auc_score as AUC

rn = np.random.default_rng(1).random((200000, 3)) * L
thr = {p: np.quantile(at(dm(p, 20), rn), 0.10) for p in ('S1', 'S2')}
x, y = survey('S1', 'g1')
t = time.time()
v = Survey(x, y, smooth=12.6).find()
print(
    '%d galaxies, %d voids, %.0f s' % (len(x), len(v['pos']), time.time() - t),
    'auto smooth %.1f' % Survey(x, y).smooth,
)
full = cat('swater', 'S1g1r')
s = inside(*tosky(full[:, :3]))
A = full[s]
e = edge(A[:, :3])
q = T(v['pos']).query(A[:, :3])[0]
print(
    'share of voids outside the survey %.3f, within 20 of an edge %.3f'
    % ((edge(v['pos']) < 0).mean(), (edge(v['pos']) < 20).mean())
)
print(
    'recovered within 8:',
    ' '.join(
        f'{lo}-{hi}: {(q[(e>=lo)&(e<hi)]<8).mean():.2f}'
        for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 50), (50, 300))
    ),
)


def get(p, g, sd):
    x, y = survey(p, g, True, True, sd=sd)
    v = Survey(x, y, smooth=12.6).find()
    return v, at(dm(p, 20), v['pos']) < thr[p], edge(v['pos']), len(x)


tr = [get('S2', f'g{k}', k) for k in (1, 2, 3)]
te = [get('S1', f'g{k}', 10 + k) for k in (1, 2, 3)]
m = EmptyScore().fit(np.concatenate([a[0]['features'] for a in tr]), np.concatenate([a[1] for a in tr]))
p = np.concatenate([m(a[0]['features']) for a in te])
Y = np.concatenate([a[1] for a in te])
ed = np.concatenate([a[2] for a in te])
dmn = np.concatenate([a[0]['delta_min'] for a in te])
rc = np.concatenate([a[0]['r_core'] for a in te])
print(
    'survey mock: galaxies',
    te[0][3],
    'voids',
    len(p),
    'truly empty %.2f' % Y.mean(),
    'AUC score %.2f, size %.2f, depth %.2f' % (AUC(Y, p), AUC(Y, rc), AUC(Y, -dmn)),
)
R = lambda s: ' '.join('%.2f->%.2f(%d)' % q for q in reliability(p[s], Y[s]))
print(
    'outside %.3f' % (ed < 0).mean(),
    'mean score edge<20 %.2f true %.2f' % (p[ed < 20].mean(), Y[ed < 20].mean()),
)
print('all', R(ed > -99))
print('edge<20', R(ed < 20))
print('edge>=20', R(ed >= 20))
rh = np.concatenate([a[0]['r_half'] for a in te])
print('r_half found for %.2f, median %.1f' % (np.isfinite(rh).mean(), np.nanmedian(rh)))
