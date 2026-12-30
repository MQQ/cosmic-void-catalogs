"""Supervoids: low points of the galaxy maps smoothed over 45 Mpc/h, far more than one galaxy spacing. Do they cool the CMB as much as they should?

    python supervoids.py make <set> <i> <work> /data      one survey or mock (sets as in job.py)      -> /data/super/<set>/0017.npz
    python supervoids.py test /data                        the cooling, real against simulated         -> /data/cross/supervoids.npz
    python supervoids.py together /data                    the average of the tests with 30, 37, 45, 52 and 60 Mpc/h, which see partly the same voids and the same noise of the CMB
    (SMOOTH=30, 37, 52 or 60 in the environment: another smoothing length. MAP=smica: another map of the CMB)

Light that crosses a void while its potential decays loses energy. For the merged supervoids of BOSS and DES this cooling was claimed to be 5.2 +- 1.6 times what the standard model gives (arXiv:1811.07812), for ordinary
voids it is not (arXiv:1608.08638, and cross.py). The claim lives on scales of 100 Mpc/h and more, so here the smoothing is much larger. The method is that of cross.py: the voids of ten simulations on the simulations' own
maps tell what to expect, the real map at the voids of the fast mocks tells the scatter, and at the voids of our own surveys its level (cross.reference).
"""

import os
import sys
import shutil
import numpy as np
import healpy as hp
import surveys
import catalog
import voids
import mocks
import cross
import growth

S = float(os.environ.get('SMOOTH', 45))
MAP = os.environ.get('MAP', 'isw')
HOME = '/super' + ('' if S == 45 else '_%d' % S)
SAMPLES = ('BGS', 'BOSS1', 'BOSS2', 'LRG1', 'LRG2', 'LRG+ELG')
GROUPS = {
    'all': SAMPLES,
    'DESI': ('BGS', 'LRG1', 'LRG2', 'LRG+ELG'),
    'BOSS': ('BOSS1', 'BOSS2'),
    'z < 0.75': SAMPLES[:5],
}
LMAX, NS = cross.LMAX, 256
SEEN = 0.7

sim, num = cross.sim, cross.num  # what to expect comes from these surveys


def make(which, i, work, folder):
    f = surveys.home(folder) + HOME + '/%s/%04d.npz' % (which, i)
    names = [
        n
        for n in SAMPLES
        if which == 'real'
        or growth.own(which)
        and which != 'c000'
        or n.startswith('BOSS') == (which.split('-')[0] in ('patchy', 'thin', 'cut', 'c000'))
    ]
    src = folder
    out = {}
    if os.path.exists(f):
        return
    if which != 'real':
        src = work + '/super%d_%s%04d' % (S, which, i)
        shutil.rmtree(src, ignore_errors=True)
        mocks.small(which, i, src, folder, {k for n in names for k in surveys.SLICES[n][0]})
    for n in names:
        s = catalog.spacing(n, src)
        X = []
        for cap in surveys.CAPS:
            p = surveys.load(n, cap, src, margin=2.5 * S, step=0.3 * S / s)
            v = voids.Sample(p.g, p.r, p.wg, p.wr, p.outline).find(sigma=S)
            d = np.sqrt((v['pos'] ** 2).sum(1))
            k = (d >= p.d0) & (d < p.d1)
            c = v['pos'][k]
            X.append(np.c_[c, v['depth'][k], p.outline.window(c, S), p.outline.cover(c, 2 * S)])
        out[n] = np.concatenate(X).astype('f4')
    if src != folder:
        shutil.rmtree(src, ignore_errors=True)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f + '.tmp.npz', **out)
    os.rename(f + '.tmp.npz', f)
    print('ok', which, i, {n: (len(v), int((v[:, 5] >= SEEN).sum())) for n, v in out.items()}, flush=True)


def skies(folder):
    """where on the sky BOSS and DESI have galaxies"""
    out = {}
    for s, n in (('BOSS', 'BOSS2'), ('DESI', 'LRG1')):
        m = [surveys.load(n, c, folder, 0.0, 0).outline for c in surveys.CAPS]
        out[s] = hp.ud_grade((m[0].sky | m[1].sky).astype('f8'), 256) > 0.5
    return out


def places(which, i, n, folder, deep, cut={}, where=None):
    """unit vectors and weights: all supervoids, weighted with their depth, or the deepest quarter alone, as rare as those of the claim. where: a map of the sky, only the voids on it"""
    x = np.load(folder + HOME + '/%s/%04d.npz' % (which, i))[n].astype('f8')
    x = x[x[:, 5] >= SEEN]
    w = -x[:, 3]
    if deep:
        w = (x[:, 3] < cut[n]) * 1.0
    d = np.sqrt((x[:, :3] ** 2).sum(1))
    v = x[:, :3] / d[:, None]
    k = w > 0
    if where is not None:
        k &= where[hp.vec2pix(256, *v.T)]
    return v[k], w[k]


def onsky(v, w, use=None):
    """the voids as a map, its transform. Their weights add up to 1"""
    if use is not None:
        k = use[hp.vec2pix(512, *v.T)]
        v, w = v[k], w[k]
    return (
        hp.map2alm(
            np.bincount(hp.vec2pix(NS, *v.T), w, 12 * NS**2) / hp.nside2pixarea(NS) / w.sum(),
            lmax=3 * NS - 1,
            iter=0,
        )
        if len(w)
        else np.zeros(hp.Alm.getsize(3 * NS - 1), complex)
    )


def one(job):
    which, i, n, folder, deep, cut, where, use = job
    v, w = places(which, i, n, folder, deep, cut, where)
    return onsky(v, w, use), len(v)


def test(folder, a=10, b=200):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    alm, use, power = cross.sky(MAP, folder)
    L = 3 * NS - 1
    alm = hp.resize_alm(alm, LMAX, LMAX, L, L)
    l = np.arange(L + 1)
    ok = (l >= a) & (l <= b)
    P = cross.smooth(power, 0.05)[: L + 1]
    out = {}
    g = (2 * l + 1) / 4 / np.pi
    sky = skies(folder)
    both = sky['BOSS'] & sky['DESI']
    ten = list(range(10))
    own = [
        {
            n: hp.almxfl(
                hp.map2alm(
                    np.load(
                        folder
                        + '/skymaps/%s%03d.npz' % ('c000_' if growth.own(sim(n)) else 'slice', num(n, i))
                    )['isw_' + n].astype('f8'),
                    lmax=L,
                    iter=1,
                ),
                1 / hp.pixwin(512, lmax=L),
            )
            for n in SAMPLES
        }
        for i in ten
    ]
    ref = {n: [('patchy' if n.startswith('BOSS') else 'ez', i) for i in range(1, 101)] for n in SAMPLES}
    lev = {n: cross.reference(n) if cross.LEVEL else ref[n] for n in SAMPLES}
    cut = {
        n: np.quantile(
            np.concatenate(
                [
                    (lambda x: x[x[:, 5] >= SEEN][:, 3])(
                        np.load(folder + HOME + '/%s/%04d.npz' % (sim(n), num(n, i)))[n]
                    )
                    for i in ten
                ]
            ),
            0.25,
        )
        for n in SAMPLES
    }
    for tag, deep, where in (
        ('all, by depth', False, None),
        ('deepest quarter', True, None),
        ('shared sky', False, both),
        ('not shared', False, ~both),
    ):
        # what to expect always comes from the whole sky of the simulations
        jobs = [
            (w, i, n, folder, deep, cut, where, use)
            for n in SAMPLES
            for w, i in dict.fromkeys([('real', 0)] + ref[n] + lev[n])
        ] + [(sim(n), num(n, i), n, folder, deep, cut, None, None) for n in SAMPLES for i in ten]
        A, s, U = {}, {}, {}
        with ProcessPoolExecutor(24, mp_context=get_context('spawn')) as ex:
            Q = {
                (*j[:3], j[7] is None): r for j, r in zip(jobs, ex.map(one, jobs))
            }  # the last: on the whole sky
        for n in SAMPLES:
            E = np.array([4 * np.pi * hp.alm2cl(own[i][n], Q[sim(n), num(n, i), n, True][0]) for i in ten])
            F = lambda q: np.where(ok, cross.smooth(E[q].mean(0)) / P, 0)
            e = np.array([(g * F([m for m in ten if not cross.same(n, i, m)]) * E[i]).sum() for i in ten])
            W = lambda u: hp.almxfl(u, F(ten) / e.mean())
            R, B = ([W(Q[w, i, n, False][0]) for w, i in x[n]] for x in (ref, lev))
            read = lambda u: ((2 * l + 1) * hp.alm2cl(u, alm)).sum()
            M = np.array([read(u) for u in R])
            U[n] = W(Q['real', 0, n, False][0]) - np.mean(B, 0)
            A[n] = read(U[n])
            s[n] = M.std(ddof=1)
            out['%s_%s' % (n, tag)] = np.array(
                [A[n], s[n], Q['real', 0, n, False][1], (g * ok * E.mean(0)).sum()]
            )
            print(
                '%-16s %-8s %4d supervoids (mocks %.0f), centre expected %.2f microkelvin | A = %.1f ± %.1f | noise of the ten simulations %.2f'
                % (
                    tag,
                    n,
                    Q['real', 0, n, False][1],
                    np.mean([Q[w, i, n, False][1] for w, i in ref[n]]),
                    (g * ok * E.mean(0)).sum(),
                    A[n],
                    s[n],
                    (e / e.mean()).std(ddof=1) / 10**0.5,
                ),
                flush=True,
            )
        C = np.array([[((2 * l + 1) * P * hp.alm2cl(U[n], U[m])).sum() for m in SAMPLES] for n in SAMPLES])
        out['covariance_' + tag] = C
        W = {}
        for g_, names in GROUPS.items():
            i = [SAMPLES.index(n) for n in names]
            y = np.array([A[n] for n in names])
            w = np.linalg.solve(C[np.ix_(i, i)], np.ones(len(i)))
            m = (w * y).sum() / w.sum()
            d = y - m
            W[g_] = np.zeros(len(SAMPLES))
            W[g_][i] = w / w.sum()
            out['filter_%s_%s' % (g_, tag)] = sum(q * U[n] for q, n in zip(W[g_], SAMPLES)).astype('c16')
            out['%s_%s' % (g_, tag)] = np.array([m, w.sum() ** -0.5])
            print(
                '%-16s %-8s A = %.2f ± %.2f (chi2 %.1f for %d)'
                % (tag, g_, m, w.sum() ** -0.5, d @ np.linalg.solve(C[np.ix_(i, i)], d), len(i) - 1),
                flush=True,
            )
        q = W['BOSS'] - W['DESI']
        print(
            '%-16s BOSS less DESI %.2f ± %.2f'
            % (tag, q @ np.array([A[n] for n in SAMPLES]), (q @ C @ q) ** 0.5),
            flush=True,
        )
    np.savez(folder + '/cross/supervoids%s%s.npz' % (HOME[6:], '' if MAP == 'isw' else '_' + MAP), **out)


def together(folder):
    alm, use, power = cross.sky(MAP, folder)
    L = 3 * NS - 1
    l = np.arange(L + 1)
    P = cross.smooth(power, 0.05)[: L + 1]
    T = [
        s
        for s in (30, 37, 45, 52, 60)
        if os.path.exists(folder + '/cross/supervoids%s.npz' % ('' if s == 45 else '_%d' % s))
    ]
    Q = [np.load(folder + '/cross/supervoids%s.npz' % ('' if s == 45 else '_%d' % s)) for s in T]
    out = {'lengths': np.array(T)}
    e = np.full(len(T), 1 / len(T))
    for tag in ('all, by depth', 'deepest quarter'):
        for g in GROUPS:
            k = '%s_%s' % (g, tag)
            y = np.array([q[k][0] for q in Q])
            C = np.array(
                [
                    [((2 * l + 1) * P * hp.alm2cl(a['filter_' + k], b['filter_' + k])).sum() for b in Q]
                    for a in Q
                ]
            )
            w = np.linalg.solve(C, np.ones(len(T)))
            m = (w * y).sum() / w.sum()
            d = y - m
            s = np.sqrt(np.diag(C))
            out[k] = np.array([m, w.sum() ** -0.5, e @ y, (e @ C @ e) ** 0.5, d @ np.linalg.solve(C, d)])
            out[k + '_each'] = np.array([y, s])
            out[k + '_covariance'] = C
            print(
                '%-16s %-8s with %s Mpc/h: %s | plain mean %.2f ± %.2f, best average %.2f ± %.2f | they agree with a chi2 of %.1f for %d | correlation of neighbours %s'
                % (
                    tag,
                    g,
                    ', '.join('%d' % t for t in T),
                    ', '.join('%.2f ± %.2f' % q for q in zip(y, s)),
                    *out[k][[2, 3, 0, 1, 4]],
                    len(T) - 1,
                    ' '.join('%.2f' % (C[i, i + 1] / s[i] / s[i + 1]) for i in range(len(T) - 1)),
                ),
                flush=True,
            )
    np.savez(folder + '/cross/supervoids_together.npz', **out)


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        make(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
    if sys.argv[1] == 'test':
        test(sys.argv[2])
    if sys.argv[1] == 'together':
        together(sys.argv[2])
