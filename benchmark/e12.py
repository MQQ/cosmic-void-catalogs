from own import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as AUC
import time

a0, a1 = 200.0, 824.0
rng = np.random.default_rng(7)


def cut(x, ramp, holes, rs):
    m = ((x > a0) & (x < a1)).all(1)
    d = x[m]
    r = rs.uniform(a0, a1, (int(20 * len(d)), 3))

    def sel(q, u):
        k = np.ones(len(q), bool)
        if ramp:
            k &= u < 1 - 0.8 * (q[:, 2] - a0) / (a1 - a0)
        if holes:
            for h in H_:
                k &= ((q[:, 0] - h[0]) ** 2 + (q[:, 1] - h[1]) ** 2) > h[2] ** 2
        return k

    return d[sel(d, rs.random(len(d)))], r[sel(r, rs.random(len(r)))]


H_ = [(300, 330, 12.0), (520, 460, 20.0), (700, 650, 8.0), (420, 720, 15.0), (650, 300, 25.0)]
# 1) edges only: compare with VERSUS (e9)
x = gal('S1', 'g1')[:, :3] % L
d, r = cut(x, 0, 0, np.random.default_rng(5))
t = time.time()
F = Fld(d, r)
v = F.voids()
print('edges only: %d galaxies, %d voids, %.0fs, grid %d' % (len(d), len(v), time.time() - t, F.n))
full = ld('swater', 'S1g1r')
ins = ((full[:, :3] > a0) & (full[:, :3] < a1)).all(1)
A = full[ins]
q, i = T(v[:, :3]).query(A[:, :3])
dist = np.minimum(A[:, :3] - a0, a1 - A[:, :3]).min(1)
dv = np.minimum(v[:, :3] - a0, a1 - v[:, :3]).min(1)
for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 100), (100, 320)):
    s = (dist >= lo) & (dist < hi)
    s2 = (dv >= lo) & (dv < hi)
    print(
        f'   dist {lo:3d}-{hi:3d}: full-box {s.sum():4d} recovered within 8: {(q[s]<8).mean():.2f} | found there {s2.sum()}'
    )


# 2) realistic: density falls 5x along z, holes, edges, redshift space. calibrate on S2, test on S1
def zs(p):
    y = p[:, :3].copy()
    y[:, 2] += p[:, 5]
    return y % L


rn = np.random.default_rng(1).random((200000, 3)) * L
thr = {p: np.quantile(at(dm(p, 20), rn), 0.10) for p in ('S1', 'S2')}
TR = [('S2', 'g1'), ('S2', 'g2'), ('S2', 'g3')]
TE = [('S1', 'g1'), ('S1', 'g2'), ('S1', 'g3')]


def prep(p, g, sd):
    d, r = cut(zs(gal(p, g)), 1, 1, np.random.default_rng(sd))
    F = Fld(d, r)
    v = F.voids()
    return F, v, F.feat(v[:, :3]), at(dm(p, 20), v) < thr[p]


P = [prep(*q, k) for k, q in enumerate(TR)]
Q = [prep(*q, 10 + k) for k, q in enumerate(TE)]
m = make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=500)).fit(
    np.concatenate([u[2] for u in P]), np.concatenate([u[3] for u in P])
)
v = np.concatenate([u[1] for u in Q])
X = np.concatenate([u[2] for u in Q])
y = np.concatenate([u[3] for u in Q])
p = m.predict_proba(X)[:, 1]


def rel(p, y):
    i = np.digitize(p, [0.2, 0.4, 0.6, 0.8])
    return ' '.join(
        f'{p[i==q].mean():.2f}->{y[i==q].mean():.2f}({(i==q).sum()})' for q in range(5) if (i == q).sum() > 15
    )


print(
    'survey mock (z-space, 5x falling density, holes): voids',
    len(v),
    'real %.2f' % y.mean(),
    'AUC radius %.2f depth %.2f score %.2f' % (AUC(y, v[:, 3]), AUC(y, -v[:, 4]), AUC(y, p)),
    '|',
    rel(p, y),
)
dv = np.minimum(v[:, :3] - a0, a1 - v[:, :3]).min(1)
for lo, hi in ((0, 20), (20, 40), (40, 320)):
    s = (dv >= lo) & (dv < hi)
    print(
        f'   edge dist {lo}-{hi}: n={s.sum()} mean score {p[s].mean():.2f} true {y[s].mean():.2f} AUC {AUC(y[s],p[s]):.2f} | {rel(p[s],y[s])}'
    )
for lo, hi in ((200, 400), (400, 620), (620, 824)):
    s = (v[:, 2] >= lo) & (v[:, 2] < hi)
    f = 1 - 0.8 * ((lo + hi) / 2 - a0) / (a1 - a0)
    print(
        f'   n(z)={5e-4*f:.1e}: n={s.sum()} mean score {p[s].mean():.2f} true {y[s].mean():.2f} AUC {AUC(y[s],p[s]):.2f} | {rel(p[s],y[s])}'
    )
