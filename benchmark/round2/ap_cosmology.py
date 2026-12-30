"""The mocks have a cosmology of their own. How far does it leak into the stretch, and what cures it? After ap_runs.py, spaces.py (all three lines of sight) and make_cosmo.sh.
make_cosmo.sh makes universes with the random phases of U101 to U108 but matter density 0.36 (H, P) or 0.26 (L, M) instead of 0.3111:
  H, L  the Hubble constant kept, so the clustering changes its shape     P, M  the physical densities kept, as the CMB fixes them
ap_cosmology.py H101 2         voids in the universe's own coordinates, along one line of sight
ap_cosmology.py P101 2 hidden  the same universe with satellites, seen through the map that assumes 0.3111, as a survey would be
ap_cosmology.py                the tables"""

import sys
import os
import time
import glob
import numpy as np
import lib
from paths import *

OWN, HID = os.path.join(WORK, 'cosmo') + '/', os.path.join(WORK, 'hidden') + '/'
OM0, OM = 0.3111, dict(H=0.36, L=0.26, P=0.36, M=0.26)
STEP = np.log(0.36 / 0.26)
_z = (np.arange(4000) + 0.5) / 8000
_E = lambda O, z: np.sqrt(O * (1 + z) ** 3 + 1 - O)
across = lambda O: np.mean(1 / _E(OM0, _z)) / np.mean(1 / _E(O, _z))
along = lambda O: _E(O, 0.5) / _E(
    OM0, 0.5
)  # scale of the map that assumes OM0, over the universe's own coordinates, at z = 0.5
stretch = lambda O: np.log(along(O) / across(O))


def measure(u, ax, hidden):
    import ap_runs
    from ap_runs import lists, NR, SM, NB

    fn = f'{HID if hidden else OWN}{u}_{ax}.npz'
    if os.path.exists(fn):
        return
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    t0 = time.time()
    out = {}
    f = f'{UNI}{u}_{"h" if hidden else "g"}1.f32'
    z, L = lib.galaxies(f, ax, 1.0)
    S = np.ones(3)
    if hidden:
        import spaces

        z = np.mod(spaces.satellites(u, ax, lib.galaxies(f, ax, 0.0)[0], z)[0], L)
        S = np.array([across(OM[u[0]])] * 2 + [along(OM[u[0]])])

    def ranks(k, R):
        o = np.empty(len(R), int)
        o[np.argsort(-R, kind='stable')] = np.arange(len(R))
        return (
            o * 5 // len(R) if k == 'split' else np.searchsorted(ap_runs.RANK * S.prod(), o, 'right') - 1
        )  # the same number of voids per volume of the map

    T = lib.Tracer(z * S, L * S)
    Q = lists(T.x, T.Ls)
    Q['gal'] = (T.x[np.random.default_rng(5).random(len(T.x)) < 0.5], None)
    out.update(ngal=np.array(len(z)), vol=np.array(S.prod()))
    for k, (c, R) in Q.items():
        lab = (0 if R is None else ranks(k, R) * 64) + lib.subbox(c, T.Ls)
        out[f'{k}|z|base|p'] = T.count(c, lab, NR * 64, SM, NB).reshape(NR, 64, NB, 2).astype('f4')
        out[f'{k}|z|base|n'] = np.bincount(lab, minlength=NR * 64).reshape(NR, 64)
    np.savez_compressed(fn, **out)
    print(u, ax, 'hidden' if hidden else 'own', round(time.time() - t0), 's', flush=True)


def tables():
    import ap_table as F
    from ap_read import Run, s, NB
    from ap_circle import BIN3, NM

    KS = ('gal', 'vide', 'videC', 'grid', 'own', 'own0.6', 'exodus')
    NAME = dict(NM, gal='galaxy pairs from 8')
    cut = lambda k: np.r_[s, s] > (8 if k == 'gal' else 0)
    sels = lambda k: [(1,)] if k == 'gal' else BIN3
    F.gcut, F.vcut = cut('gal'), cut('vide')
    name = lambda f: os.path.basename(f)[:-4]
    st = lambda r, k, m='z|base': np.nan_to_num(
        np.concatenate([r.get(f'{k}|{m}', w)[0][cut(k)] for w in sels(k)])
    )
    base = {name(f): r for f, r in zip(F.files, F.R)}
    SP = []
    for f in F.files:
        if os.path.exists(SPACE + name(f) + '.npz'):
            base[name(f)].z.update(
                {k: v for k, v in np.load(SPACE + name(f) + '.npz').items() if k[-2:] in ('|p', '|n')}
            )
            SP.append(name(f))

    def load(d, t):
        o = {}
        for f in sorted(glob.glob(f'{d}{t}*.npz')):
            r = object.__new__(Run)
            r.z, r.c, r.has2 = dict(np.load(f)), {}, False
            u = name(f)
            r.n = (
                float(r.z['ngal']) / float(r.z['vol']) / 1024**3
                if 'ngal' in r.z
                else os.path.getsize(f'{UNI}{u.split("_")[0]}_g1.f32') / 24 / 1024**3
            )
            o['U' + u[1:]] = r
        return o

    own, hid = {t: load(OWN, t) for t in 'HLPM'}, {t: load(HID, t) for t in 'PM'}
    byu = lambda d: {
        u: np.mean([v for f, v in d.items() if f[:4] == u], 0) for u in sorted({f[:4] for f in d})
    }

    class Obs:
        """one statistic: its noise, and what each parameter does to it in every universe"""

        def __init__(o, k):
            X, bad = F.data(k, 'z', sels(k))
            o.J = [x[0] for x in X]
            o.bad = bad
            D = byu({f: x[1] for f, x in zip(base, X)})
            o.m = len(next(iter(D.values()))) - 3
            o.rows = [{u: d[i] for u, d in D.items()} for i in range(3 + o.m)]
            a, b = ('z|sat', 'z|base') if k == 'gal' else ('ss', 'zz')
            o.sat = byu({f: st(base[f], k, a) - st(base[f], k, b) for f in SP})
            o.own = {t: byu({f: st(r, k) - st(base[f], k) for f, r in own[t].items()}) for t in 'HLPM'}
            o.hid = {t: byu({f: st(r, k) - st(base[f], k) for f, r in hid[t].items()}) for t in 'PM'}
            o.done()

        def done(o):
            o.Ci = F.inv(np.mean([63 / 64 * (j - j.mean(0)).T @ (j - j.mean(0)) for j in o.J], 0), o.bad)
            o.shape = {u: (o.own['H'][u] - o.own['L'][u]) / STEP for u in o.own['H'] if u in o.own['L']}

        def __add__(a, b):  # stretch, growth, size, satellites and shape shared, amplitudes separate
            o = object.__new__(Obs)
            o.J = [np.concatenate(j, 1) for j in zip(a.J, b.J)]
            o.bad = np.r_[a.bad, b.bad]
            o.m = a.m + b.m
            j = lambda x, y: {u: np.r_[x[u], y[u]] for u in x if u in y}
            za, zb = np.zeros(len(a.bad)), np.zeros(len(b.bad))
            o.rows = (
                [j(x, y) for x, y in zip(a.rows[:3], b.rows[:3])]
                + [{u: np.r_[v, zb] for u, v in r.items()} for r in a.rows[3:]]
                + [{u: np.r_[za, v] for u, v in r.items()} for r in b.rows[3:]]
            )
            o.sat = j(a.sat, b.sat)
            o.own, o.hid = (
                {t: j(getattr(a, n)[t], getattr(b, n)[t]) for t in getattr(a, n)} for n in ('own', 'hid')
            )
            o.done()
            return o

        def solve(o, extra, prior, skip=()):
            """(matrix of the fit, weights): products between different universes only, so that noise in the learned response does not count as signal"""
            R_ = [{u: v for u, v in r.items() if u not in skip} for r in o.rows + extra]
            S = [sum(r.values()) for r in R_]
            n = len(R_)
            M = np.empty((n, n))
            for i in range(n):
                for j in range(i, n):
                    both = R_[i].keys() & R_[j].keys()
                    M[i, j] = M[j, i] = (
                        S[i] @ o.Ci @ S[j] - sum(R_[i][u] @ o.Ci @ R_[j][u] for u in both)
                    ) / (len(R_[i]) * len(R_[j]) - len(both))
            for i, p in enumerate(prior):
                M[3 + o.m + i, 3 + o.m + i] += 0 if p is None else p**-2
            return M, np.array([x / len(r) for x, r in zip(S, R_)]) @ o.Ci

        def find(o, y, extra, prior, truth=(1.0, 0.0), loo=True):
            """mean result over the test universes, each analysed without what it taught itself; error by leaving out one universe at a time"""

            def T(skip=()):
                v = []
                for u, d in y.items():
                    if u in skip:
                        continue
                    M, W = o.solve(extra, prior, (*skip, u) if loo else skip)
                    b = W @ d
                    for i, p in enumerate(prior):
                        b[3 + o.m + i] += 0 if p is None else truth[i] * p**-2
                    v.append(np.linalg.solve(M, b))
                return np.mean(v, 0)

            t, e2_ = T(), 0
            for g in (list(y), [u for u in o.rows[0] if u not in y]):
                if len(g) > 1:
                    J = np.array([T((u,)) for u in g])
                    e2_ = e2_ + (len(g) - 1) / len(g) * ((J - J.mean(0)) ** 2).sum(0)
            return t, e2_**0.5

        def error(o, extra, prior):
            f = lambda skip=(): 100 * np.sqrt(
                np.maximum(np.diag(np.linalg.inv(o.solve(extra, prior, skip)[0]))[:2], 0)
            )
            J = np.array([f((u,)) for u in o.rows[0]])
            return f(), np.sqrt((len(J) - 1) / len(J) * ((J - J.mean(0)) ** 2).sum(0))

    O = {k: Obs(k) for k in KS}
    G = O['gal']
    both = {k: G + O[k] for k in KS[1:]}
    show = (
        [(NAME['gal'], G)]
        + [(NAME[k], O[k]) for k in KS[1:]]
        + [(NAME[k] + ' and pairs', both[k]) for k in ('vide', 'own', 'own0.6', 'exodus')]
    )
    print(
        'Runs in own coordinates:',
        {t: len(v) for t, v in own.items()},
        ' hidden:',
        {t: len(v) for t, v in hid.items()},
    )
    g = {t: 100 * stretch(OM[t]) for t in 'HLPM'}
    print(
        '\n1  THE MOCKS HAVE THE WRONG MATTER DENSITY, 0.05 too low for a universe H or P, too high for L or M. By how much the fitted stretch is then off, per cent (error)\n   For comparison, the real stretch between these cosmologies at z = 0.5: %+.2f for H and P, %+.2f for L and M'
        % (g['H'], g['L'])
    )
    for nm, o in show:
        print(
            '%-32s' % nm
            + ''.join(
                ' | %s %+5.2f (%.2f)' % (t, 100 * r[0][0], 100 * r[1][0])
                for t in 'HLPM'
                if len(o.own[t]) > 1
                for r in [o.find(o.own[t], [], (), loo=False)]
            ),
            flush=True,
        )
    CASE = (
        ('no satellites, one cosmology', lambda o: [], ()),
        ('satellites known to 20%, one cosmology', lambda o: [o.sat], (0.2,)),
        ('and the shape of the clustering free', lambda o: [o.sat, o.shape], (0.2, None)),
        ('satellites free too', lambda o: [o.sat, o.shape], (None, None)),
    )
    print(
        '\n2  ERROR OF ONE CUBE ON THE STRETCH AND ON THE GROWTH, per cent, by what the mocks teach\n%-32s | '
        % ''
        + ' | '.join(c[0] for c in CASE)
    )
    for nm, o in show:
        print(
            '%-32s' % nm
            + ''.join(
                ' | %5.2f (%.2f), %4.1f' % (a[0], e_[0], a[1])
                for c in CASE
                for a, e_ in [o.error(c[1](o), c[2])]
            ),
            flush=True,
        )
    print(
        '\n3  HIDDEN UNIVERSES, seen through the map that assumes 0.3111, satellites included. True stretch %+.2f (P, matter density 0.36) and %+.2f (M, 0.26). Found, by what the mocks teach'
        % (g['P'], g['M'])
    )
    for nm, o in show:
        for t in 'PM':
            if len(o.hid[t]) > 1:
                print(
                    '%-32s %s' % (nm, t)
                    + ''.join(
                        ' | %s: %+5.2f (%.2f)' % (c[0], 100 * r[0][0], 100 * r[1][0])
                        for c in CASE[:3]
                        for r in [o.find(o.hid[t], c[1](o), c[2])]
                    ),
                    flush=True,
                )


if __name__ == '__main__':
    measure(sys.argv[1], int(sys.argv[2]), len(sys.argv) > 3) if len(sys.argv) > 2 else tables()
