"""What the final method says about universes that are not the assumed one (recipes.py): known ones, which teach how large its misses are, and the hidden ones of the test set (sealed.py).

    python others.py read w /data/flat64       reads the voids of all known universes with growth.py, as if each were the real one   -> /data/flat64/growth/others_w.npz
    python others.py truth w /data/flat64      what should come out                                                                  -> /data/flat64/growth/truth_w.npz
    python others.py miss w /data/flat64       both together: the misses, and the error that they add to the paper's results                 -> /data/flat64/growth/universes.npz, which cosmology.py reads
    python others.py read u /data/flat64       the hidden ones. Prints the readings only
    python others.py truth u /data/flat64      once, after the readings are committed (docs/test-set.md)
    python others.py judge /data/flat64        did the method pass?
    python others.py raise /data/flat64        after the test set, before the real surveys: raises the errors to what the test shows

Each universe has the random waves of phase 0 of the assumed one and is seen by the same four observers, so the surveys of r00 by these observers are its twins: what the reading of a survey says more or less than that of its twin
is free of most of the chance in it. What is left comes from the galaxies, which are drawn anew in each universe. All universes have the same twins, so the chance in those would look like a miss that all share. Therefore a twin is the mean of
eight draws: r00 and d01 to d07 of recipes.py. Growth means f sigma8 over that of the assumed universe, with the clustering of the matter taken at the scales where the galaxies' clustering is matched (0.02 to 0.08 h/Mpc in our map).

The error for other universes: for each sample the rms of its misses in the ten known universes, less the noise that is left between a survey and its twin. That noise is the scatter between
the draws. If the universe is another one, it is so for all samples at once. So their misses go together, by as much as the rms miss of the average asks for.
"""

import os
import sys
import re
import json
import glob
import numpy as np
import surveys
import growth
import cosmology
import universes
import recipes
import sealed

NAMES = tuple(n for n in growth.SAMPLES if n != 'SDSS')
VIEWS = range(4)
PHASES = range(6)
KEYS = {
    'BGS20': (('BGS20', '0.200'),),
    'BGS': (('BGS', '0.300'),),
    'BOSS1': (('BOSS', '0.400'),),
    'BOSS2': (('BOSS', '0.650'),),
    'LRG1': (('LRG', '0.500'),),
    'LRG2': (('LRG', '0.725'),),
    'LRG+ELG': (('LRG', '0.950'), ('ELG', '0.950')),
}
POWER = 'https://raw.githubusercontent.com/abacusorg/AbacusSummit/main/Cosmologies/abacus_cosm%03d/CLASS_power'  # the matter's power spectrum at z = 1, linear theory


def redshifts(folder):
    """the mean redshift of the voids in the simulated surveys, by sample"""
    from astropy.table import Table

    out = {}
    for n in growth.SAMPLES:
        z = [
            np.asarray(t['z'])[np.asarray(t['clear'])]
            for v in VIEWS
            for c in surveys.CAPS
            for f in ['%s/mocks/r00/%04d/%s_%s_small.fits' % (folder, v, n, c)]
            if os.path.exists(f)
            for t in [Table.read(f)]
        ]
        out[n] = float(np.concatenate(z).mean()) if z else np.nan
    return out


def there(kind, folder):
    return sorted(
        w for w in map(os.path.basename, glob.glob(folder + '/mocks/%s[0-9]*' % kind)) if w[1:].isdigit()
    )


def read(kind, folder):
    """the five numbers of growth.py for every survey: array (sample, observer, number), and those of the twins"""
    U, T = there(kind, folder), ['r00'] + there('d', folder)
    out = {u: np.full((len(NAMES), 4, 5), np.nan) for u in U + T}
    err, H, S, N = [], [], [], []
    R = [w for q in growth.PAIRS for w in q]
    for a, n in enumerate(NAMES):
        r = growth.Reader(growth.Sample(n, folder), {})
        f = r.scatter()
        e = r.error(f)
        ref = np.mean(list(r.new.values()), 0)
        err.append(e)
        H.append(r.shifts())
        S.append(r.again())
        N.append(
            [
                [
                    np.mean(
                        [
                            r(growth.vector(r.S.H[w][i], r.q), r.new[i])[0] - r.one
                            for i in range(10 * p, 10 * p + 4)
                        ],
                        0,
                    )
                    for p in PHASES
                ]
                for w in R
            ]
        )
        for u in U + T:
            for v in VIEWS:
                d = growth.where(u, v, folder)
                if all(os.path.exists(d + '/%s_NGC_%s.npz' % (n, k)) for k in growth.KINDS):
                    x = growth.vector(growth.grab((u, v, n, folder)), r.q)
                    out[u][a, v] = r(x, ref)[0]
        twin = np.mean([out[t][a] for t in T], 0)
        for u in U:
            p = np.nanmean(out[u][a] - twin, 0)
            print(
                '%-8s %s: ' % (n, u)
                + growth.line(r.names, r.one + p)
                + ' (less the twins, mean of %d observers)' % np.isfinite(out[u][a, :, 0]).sum(),
                flush=True,
            )
    draws = np.array([out.pop(t) for t in T])
    np.savez(
        folder + '/growth/others_%s.npz' % kind,
        names=np.array(NAMES),
        error=np.array(err),
        halos=np.array(H),
        sims=np.array(S),
        recipes=np.array(N),
        r00=draws.mean(0),
        draws=draws,
        **out,
    )


# ---------------------------------------------------------------- the truth


def header(c, z):
    """from the simulation itself: matter density, dark energy, growth rate and growth factor of one output"""
    h = universes.part(universes.URL % (c, 0, z, 0), 0, 100000)
    t = h[: h.find(b'\n...')].decode('latin1')
    return {
        k: float(re.search(r'\n  %s: (\S+)' % k, t).group(1))
        for k in ('Omega_M', 'w0', 'wa', 'f_growth', 'Growth', 'Redshift')
    }


def matter(c, z, cos, D):
    """the linear power spectrum of the matter at z in bins of 0.01 h/Mpc, as our map shows it (without the motions). D: growth factor at z over that at z = 1"""
    import urllib.request

    k, p = np.loadtxt(urllib.request.urlopen(POWER % c, timeout=60)).T[:2]
    q = np.arange(20) * 0.01 + 0.005
    return recipes.observed(np.exp(np.interp(np.log(q), np.log(k), np.log(p))) * D**2, cos, z)


def one(c, key, cache={}):
    """growth rate times clustering of the matter for the galaxies of one kind in the universe c, as they show it at their own redshift, and the geometry"""
    if (c, key) not in cache:
        q = recipes.TRACERS[key]
        z = float(np.mean(q['z']))
        h, h1 = header(c, key[1]), header(c, '1.100')
        cos = (h['Omega_M'], h['w0'], h['wa'])
        s = h['Redshift']
        aH = lambda x: universes.E(x, *cos) / (1 + x)
        D1 = h1['Growth'] * growing(cos, h1['Redshift'], 1.0)
        P = matter(c, z, cos, h['Growth'] / D1)
        cache[c, key] = h['f_growth'] * np.sqrt(P[recipes.K]) * aH(s) / aH(z), cos
    return cache[c, key]


def growing(cos, z0, z1):
    """growth factor at z1 over that at z0, for a small step"""
    a = np.linspace(np.log(1 / (1 + z0)), np.log(1 / (1 + z1)), 200)
    z = np.exp(-a) - 1
    om = cos[0] * (1 + z) ** 3 / universes.E(z, *cos) ** 2
    return float(np.exp(((om[1:] ** 0.55 + om[:-1] ** 0.55) / 2 * np.diff(a)).sum()))


def truth(kind, folder):
    """for each universe and sample: growth over the assumed one's, the stretch, the change of scale across the line of sight, and beta as the galaxies in the box show it, over that in r00"""
    out = {}
    B = np.load(folder + '/growth/others_%s.npz' % kind)
    Z = redshifts(folder)
    home = lambda u: (os.path.dirname(sealed.FILE) if u[0] == 'u' else recipes.OUT) + '/' + u
    for u in there(kind, folder):
        c = recipes.universe(u)
        T = []
        for n in NAMES:
            f, w, bt = [], [], []
            for k in KEYS[n]:
                (x, cos), (y, c0) = one(c, k), one(0, k)
                f.append(float(np.mean(x / y)))
                q, q0 = np.load(home(u) + '/ph000_%s_z%s.npz' % k), np.load(
                    home('r00') + '/ph000_%s_z%s.npz' % k
                )
                beta = lambda q: (lambda t: (-2 / 3 + (4 / 9 + 0.8 * (t - 1)) ** 0.5) / 0.4)(
                    (q['squashed'] / q['power'])[recipes.K].mean()
                )
                bt.append(beta(q) / beta(q0))
                w.append(1.0)
            z = Z[n]
            T.append(
                [
                    np.mean(f),
                    universes.ratio(z, *cos) / universes.ratio(z, *c0) - 1,
                    universes.distance(z, *c0) / universes.distance(z, *cos) - 1,
                    np.mean(bt),
                ]
            )
        out[u] = np.array(T)
        print(
            '%s%s: matter density %.3f, w0 %+.2f, wa %+.2f | '
            % (u, '' if kind == 'w' else ' is c%03d' % c, *cos)
            + ', '.join(
                '%s growth %.3f, stretch %+.4f (beta in the box %.3f)' % (n, t[0], t[1], t[3])
                for n, t in zip(NAMES, T)
            ),
            flush=True,
        )
    np.savez(folder + '/growth/truth_%s.npz' % kind, **out)


# ---------------------------------------------------------------- readings against the truth

WHAT = ('growth', 'stretch')


class Both:
    """the readings and the truth of all universes of one kind: got, true (universe, sample, observer, growth or stretch), and the twins' readings"""

    def __init__(s, kind, folder):
        B, T, K = (
            np.load(folder + f)
            for f in ('/growth/others_%s.npz' % kind, '/growth/truth_%s.npz' % kind, '/cosmology/bias.npz')
        )
        s.U = [u for u in T.files]
        beta = np.array([K[n][4] for n in NAMES])
        g = lambda b, t: b * np.sqrt(
            cosmology.kaiser(t) / cosmology.kaiser(b * t)
        )  # as cosmology.py makes f sigma8 out of b
        two = lambda x, t: np.stack([g(x[..., 0], t), x[..., 1]], -1)
        t4 = beta[:, None]
        s.got = np.array([two(B[u], t4) for u in s.U])
        s.twin = two(B['r00'], t4)
        s.true = np.array([T[u][:, None, :2] for u in s.U])
        up = (g(1 + 1e-3, beta) - g(1 - 1e-3, beta)) / 2e-3  # what a small change of b does to the growth
        s.f = f = np.stack([up, np.ones(len(NAMES))], 1)
        s.err = B['error'][:, :2] * f
        s.H = B['halos'][:, :, :2] * f[:, None]
        s.sims = B['sims'][:, :, :2] * f[:, None]
        s.N = B['recipes'][..., :2] * f[:, None, None]
        s.draws = two(B['draws'], t4).mean(2)
        s.miss = (s.got - s.twin - s.true + np.array([1.0, 0.0])).mean(
            2
        )  # less the twins, the mean of the observers: (universe, sample, 2)

    def cov(s, j, part=None):
        return cosmology.together(NAMES, s.err[:, j], s.sims, j, s.H[:, :, j].T) + (
            0 if part is None else cosmology.common(*part)
        )

    def weights(s, j, part=None):
        w = np.linalg.solve(s.cov(j, part), np.ones(len(NAMES)))
        return w / w.sum()

    def noise(s, w=None, j=0):
        """what is left of the chance between a survey and its twin: the scatter between the draws of the twins (or, without those, between the simulations of the same difference for the other recipes). For each sample, or for the average with weights w"""
        if len(s.draws) > 2:
            x = s.draws[..., j] if w is None else s.draws[..., j] @ w
            return x.var(0, ddof=1) * (1 + 1 / len(x))
        x = s.N[..., j] if w is None else np.tensordot(w, s.N[..., j], 1)
        return ((x - x.mean(-1, keepdims=True)) ** 2).sum(-1).mean(-1) / (x.shape[-1] - 1)


def miss(folder):
    b = Both('w', folder)
    out = {}
    for j, k in enumerate(WHAT):
        n = b.noise(j=j)
        size = np.maximum((b.miss[..., j] ** 2).mean(0) - n, 0) ** 0.5
        w = b.weights(j)
        for _ in range(3):
            a = b.miss[..., j] @ w
            na = b.noise(w, j)
            tot = max((a**2).mean() - na, 0.0)
            alone = ((w * size) ** 2).sum()
            all_ = (w @ size) ** 2
            rho = float(np.clip((tot - alone) / max(all_ - alone, 1e-12), 0, 1))
            w = b.weights(j, (size, rho))
        print('--- %s: the misses, less the twins' % k)
        f = '%+.3f' if j == 0 else '%+.4f'
        for u, m, t in zip(b.U, b.miss[..., j], b.true[..., 0, j]):
            print(
                '%s  ' % u
                + '  '.join('%s %s' % (x, f % y) for x, y in zip(NAMES, m))
                + '  | average '
                + f % (m @ w)
                + ', the truth between '
                + f % t.min()
                + ' and '
                + f % t.max()
            )
        print(
            'rms   '
            + '  '.join('%s %s' % (x, f % y) for x, y in zip(NAMES, (b.miss[..., j] ** 2).mean(0) ** 0.5))
            + '  | average '
            + f % (a**2).mean() ** 0.5
        )
        print(
            'noise '
            + '  '.join('%s %s' % (x, f % y) for x, y in zip(NAMES, n**0.5))
            + '  | average '
            + f % na**0.5
        )
        print(
            'the error that this adds: '
            + '  '.join('%s %s' % (x, f % y) for x, y in zip(NAMES, size))
            + ' with correlation %.2f | average ' % rho
            + f % (w @ cosmology.common(size, rho) @ w) ** 0.5
            + ', mean miss '
            + f % a.mean()
        )
        out[k] = np.r_[size, rho]
    np.savez(folder + '/growth/universes.npz', names=np.array(NAMES), **out)


def judge(folder, kind='u', sets=10000):
    """rules 1 to 3 of docs/test-set.md. kind w: a rehearsal with the known universes, from which the errors themselves were learned"""
    b = Both(kind, folder)
    U = np.load(folder + '/growth/universes.npz')
    rng = np.random.default_rng(2026)
    nu, ns = len(b.U), len(NAMES)
    total, drawn = 0.0, np.zeros(sets)
    passed = []
    for j, k in enumerate(WHAT):
        size, rho = U[k][:-1], U[k][-1]
        err = np.sqrt(b.err[:, j] ** 2 + size**2)
        x = b.got[..., j] - b.true[..., j]
        total += ((x / err[None, :, None]) ** 2).sum()
        C = cosmology.together(NAMES, np.sqrt(b.err[:, j] ** 2 - (b.H[:, :, j] ** 2).sum(1)), b.sims, j)
        p = b.sims[..., j].reshape(ns, -1, 4)
        p = p - p.mean(1, keepdims=True)
        c = np.mean([np.clip(np.corrcoef(q.T)[np.triu_indices(4, 1)].mean(), 0, 1) for q in p])
        L = np.linalg.cholesky(C)
        M = np.linalg.cholesky(cosmology.common(size, rho) + 1e-12 * np.eye(ns))
        z = lambda *a: rng.normal(size=a)
        chance = np.einsum('ab,sbv->sav', L, c**0.5 * z(sets, ns, 1) + (1 - c) ** 0.5 * z(sets, ns, 4))
        own = np.einsum('ab,sub->sua', M, z(sets, nu, ns)) + np.einsum(
            'ah,suh->sua', b.H[:, :, j], z(sets, nu, b.H.shape[1])
        )
        drawn += (((chance[:, None] + own[..., None]) / err[None, None, :, None]) ** 2).sum((1, 2, 3))
        print(
            '%s: misses over the total error, rms by sample: ' % k
            + '  '.join(
                '%s %.2f' % (n, y) for n, y in zip(NAMES, ((x / err[None, :, None]) ** 2).mean((0, 2)) ** 0.5)
            )
            + ' | the four observers go together by %.2f' % c
        )
    chance_ = float((drawn >= total).mean())
    passed.append(chance_ >= 0.01)
    print(
        'RULE 1: the sum of the %d squares is %.0f, in %d sets drawn from the errors %.0f (middle), %.4f of them have more: %s'
        % (2 * nu * ns * 4, total, sets, np.median(drawn), chance_, 'passed' if passed[-1] else 'FAILED')
    )
    for j, k in enumerate(WHAT):
        part = U[k][:-1], U[k][-1]
        w = b.weights(j, part)
        a = b.miss[..., j] @ w
        e = a.std(ddof=1) / nu**0.5
        f = '%+.4f'
        passed.append(abs(a.mean()) <= 2 * e)
        print(
            'RULE 2, %s: the averages of the universes less their twins miss by ' % k
            + ' '.join(f % y for y in a)
            + ' | mean %+.4f ± %.4f (%+.1f sigma): %s'
            % (a.mean(), e, a.mean() / e, 'passed' if passed[-1] else 'FAILED')
        )
        say = (((w @ b.H[:, :, j]) ** 2).sum() + w @ cosmology.common(*part) @ w + b.noise(w, j)) ** 0.5
        rms = (a**2).mean() ** 0.5
        passed.append(rms <= 1.3 * say)
        print(
            'RULE 3, %s: rms %.4f, the errors say %.4f (recipes %.4f, universes %.4f, noise between twins %.4f), ratio %.2f: %s'
            % (
                k,
                rms,
                say,
                ((w @ b.H[:, :, j]) ** 2).sum() ** 0.5,
                (w @ cosmology.common(*part) @ w) ** 0.5,
                b.noise(w, j) ** 0.5,
                rms / say,
                'passed' if passed[-1] else 'FAILED',
            )
        )
    print('%d of %d passed' % (sum(passed), len(passed)))


def raised(folder):
    """after the test set: the averages miss by more than the errors say, because the samples miss together. As the rule asks (docs/test-set.md), the paper's errors get one more part, just large enough. It is the same in all samples"""
    b = Both('u', folder)
    f = folder + '/growth/universes.npz'
    U = dict(np.load(f))
    for j, k in enumerate(WHAT):
        part = U[k][:-1], U[k][-1]
        w = b.weights(j, part)
        a = b.miss[..., j] @ w
        say = (((w @ b.H[:, :, j]) ** 2).sum() + w @ cosmology.common(*part) @ w + b.noise(w, j)) ** 0.5
        rms = (a**2).mean() ** 0.5
        x = max(rms**2 - say**2, 0) ** 0.5
        m = b.miss[..., j] - np.outer(a, np.ones(len(NAMES)))
        U[k + '_shared'] = np.array(x)
        go = lambda C: (C / np.sqrt(np.outer(np.diag(C), np.diag(C))))[np.triu_indices(len(NAMES), 1)].mean()
        C = b.H[:, :, j].T @ b.H[:, :, j] + cosmology.common(*part) + np.diag(b.noise(j=j))
        print(
            '%s: rms miss of the average %.4f, the errors say %.4f, so all samples get one more error of %.4f, the same in all. The misses of two samples go together by %.2f, the errors said %.2f, and say %.2f now'
            % (
                k,
                rms,
                say,
                x,
                np.corrcoef(b.miss[..., j].T)[np.triu_indices(len(NAMES), 1)].mean(),
                go(C),
                go(C + x * x),
            )
        )
    np.savez(f, **U)


if __name__ == '__main__':
    job, folder = sys.argv[1], sys.argv[-1]
    if job == 'read':
        read(sys.argv[2], folder)
    if job == 'truth':
        truth(sys.argv[2], folder)
    if job == 'miss':
        miss(folder)
    if job == 'judge':
        judge(folder, *sys.argv[2:-1])
    if job == 'raise':
        raised(folder)
