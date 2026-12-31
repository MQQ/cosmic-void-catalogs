"""Do cleaned halos change what we expect of the voids? Our own mocks (recipes.py) put galaxies into the halos of AbacusSummit as its halo finder left them. The team of these simulations recommends a second version, cleaned afterwards with merger
trees: a halo that had been part of a larger one before is given back to it. We noticed on 31 December 2026, after the final reading, that we had used the first version. Here the mocks r00 are made again from the cleaned halos, with the same random
numbers for each halo. The number of satellites is tuned again, so that the galaxies cluster as strongly as before. Then the mocks are searched and read like all others.

    python cleaned.py fetch 3 0.650 <halos>                   the halos of simulation 3 with their cleaned masses, in the form in which recipes.py keeps halos. RAW=<folder>: also as they were. Needs the environment abacus
    HALOS=<halos> SURVEYS=<surveys> python recipes.py tune r00 /data          (and make r00 3 /data) in a copy of this folder, because tune writes to recipes.json
    FLAT=64 SURVEYS=<surveys> python job.py r00 32 <work> <out> novide        what observer 2 sees in simulation 3, searched. <out> needs a link to /data/small
    RULER=r00 python cleaned.py weights /data/flat64 <out>    the weights with which the final method reads each sample, and the vectors of the published mocks
    RULER=r00 python cleaned.py vectors <out>                 what the searched mocks look like, in one small file (<out>/vectors_<machine>.pkl)
    python cleaned.py read <out>                              growth and stretch in the mocks from cleaned halos, less those in the published ones
    RULER=r00 python cleaned.py chance /data <out>            is the chance of being truly empty, learned in the published mocks, right in those from cleaned halos? Mocks 0 to 3, searched in the usual maps (FLAT not set)
"""

import os
import sys
import re
import glob
import struct
import time
import pickle
import numpy as np

CLEAN = 'https://data.desi.lbl.gov/public/cosmosim/AbacusSummit/cleaning/AbacusSummit_base_c%03d_ph%03d/z%s/cleaned_halo_info/cleaned_halo_info_%03d.asdf'
NAMES = ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'LRG1', 'BOSS2', 'LRG2', 'LRG+ELG')


def columns(url, names):
    """these columns of a file on the server, and its header, as in universes.halos. Only the bytes that are needed are fetched"""
    import abacusnbody.data.asdf as A
    from universes import part

    h = part(url, 0, 100000)
    t = h[: h.find(b'\n...')].decode('latin1')
    e = part(url, -20000, 0)
    at = [int(q) for q in re.findall(rb'- (\d+)', e[e.find(b'BLOCK INDEX') :])]
    c = {}
    for k in names:
        s, kind = re.search(
            r'\n  %s: !core/ndarray-1.0.0\n    source: (\d+)\n    datatype: (\w+)' % k, t
        ).groups()
        s = int(s)
        b = part(url, at[s], at[s + 1])
        n = struct.unpack('>H', b[4:6])[0]
        used, size = struct.unpack('>QQ', b[22:38])
        out = np.empty(size, 'u1')
        assert b[:4] == b'\xd3BLK' and b[10:14] == b'blsc'
        A.BloscCompressor().decompress([b[6 + n : 6 + n + used]], memoryview(out))
        c[k] = out.view(kind)
    return c, lambda k: float(re.search(r'\n  %s: (\S+)' % k, t).group(1))


def fetch(p, z, out):
    from concurrent.futures import ThreadPoolExecutor
    from universes import URL, COLUMNS, L
    from recipes import TRACERS, outputs

    p = int(p)
    least = min(TRACERS[k, z]['least'] for k in outputs()[z])
    t0 = time.time()

    def one(i):
        c, num = columns(URL % (0, p, z, i), COLUMNS)
        n = columns(CLEAN % (0, p, z, i), ['N_total'])[0]['N_total']
        assert len(n) == len(c['N'])
        m, new = c['N'] * num('ParticleMassHMsun'), n * num('ParticleMassHMsun')
        km = num('VelZSpace_to_kms')
        parts = []
        for q in (
            m > least,
            (m <= least) & (new > least),
        ):  # first the halos that the published mocks used, in the same order, then those that only now are heavy enough
            three = lambda x: x.reshape(-1, 3)[q]
            r = c['r100_L2com'][q] * L / 32000
            parts.append(
                [
                    x.astype('f4')
                    for x in (
                        new[q],
                        three(c['x_L2com']) * L,
                        three(c['v_L2com']) * km,
                        c['sigmav3d_L2com'][q] * km,
                        c['r25_L2com_i16'][q] * r,
                        c['r98_L2com_i16'][q] * r,
                        m[q],
                    )
                ]
            )
        return parts, [num(k) for k in ('Omega_M', 'w0', 'wa')]

    with ThreadPoolExecutor(4) as ex:
        Q = list(ex.map(one, range(34)))
    first, later = ([np.concatenate([q[0][j][i] for q in Q]) for i in range(7)] for j in (0, 1))
    cos = np.array(Q[0][1])
    f = '/c000_ph%03d_z%s.npz' % (p, z)

    def save(folder, H):
        os.makedirs(folder, exist_ok=True)
        np.savez(folder + f + '.tmp.npz', cosmology=cos, **{'h%d' % i: x for i, x in enumerate(H)})
        os.rename(folder + f + '.tmp.npz', folder + f)

    if os.environ.get('RAW'):
        save(os.environ['RAW'], [first[6]] + first[1:6])
    new, old = first[0], first[6]
    H = [np.concatenate([a, b]) for a, b in zip(first[:6], later[:6])]
    H[0][H[0] == 0] = least / 100
    save(out, H)  # a halo that was given back keeps its place in the list, but is too light for a galaxy
    print(
        'phase %d z = %s: %d halos above %.1e solar masses / h, %d of them given back to others (%.2f%%), %d more reach this mass. Heavier by more than 10%%: %.2f%%, above 1e13: given back %.2f%%, heavier %.2f%%. %.0f s'
        % (
            p,
            z,
            len(old),
            least,
            (new == 0).sum(),
            100 * (new == 0).mean(),
            len(later[0]),
            100 * (new > 1.1 * old).mean(),
            100 * (new[old > 1e13] == 0).mean(),
            100 * (new > 1.1 * old)[old > 1e13].mean(),
            time.time() - t0,
        ),
        flush=True,
    )


def weights(flat, out):
    import early

    early.NAMES = NAMES
    early.weights(flat, out)


def vectors(out):
    """what the galaxies around the voids of each mock look like, 34 numbers for each sample, in one small file for this machine, so that several can share the work"""
    import socket
    import growth as G

    P = pickle.load(open(out + '/weights.pkl', 'rb'))
    V = {
        n: {
            i: G.vector(G.grab(('r00', i, n, out)), P[n]['q'])
            for i in sorted(P[n]['base'])
            if all(
                os.path.exists('%s/mocks/r00/%04d/%s_%s_%s.npz' % (out, i, n, c, k))
                for c in G.CAPS
                for k in G.KINDS
                if not (n == 'SDSS' and c == 'SGC')
            )
        }
        for n in NAMES
    }
    pickle.dump(V, open(out + '/vectors_%s.pkl' % socket.gethostname(), 'wb'))
    print({n: len(v) for n, v in V.items()})


def read(out):
    P = pickle.load(open(out + '/weights.pkl', 'rb'))
    V = {n: {} for n in NAMES}
    S = []
    for f in glob.glob(out + '/vectors_*.pkl'):
        [V[n].update(v) for n, v in pickle.load(open(f, 'rb')).items()]
    for n in NAMES:
        p = P[n]
        names = list(p['names'])
        have = sorted(V[n])
        if len({i // 10 for i in have}) < 2:
            continue
        d = np.array([(V[n][i] - p['base'][i]) @ p['W'] for i in have])
        phase = np.array(have) // 10
        m = np.array([d[phase == q].mean(0) for q in np.unique(phase)])
        use = [names.index(k) for k in ('b', 'e')]
        v, s = m.mean(0), m.std(0, ddof=1) / len(m) ** 0.5
        print(
            '%-8s %2d mocks in %2d simulations: growth %+.4f +- %.4f (%+.2f of the error), stretch %+.4f +- %.4f (%+.2f)'
            % (n, len(have), len(m), *(x for j in use for x in (v[j], s[j], v[j] / p['error'][j])))
        )
        S.append((n, dict(zip(np.unique(phase), m[:, use])), [p['error'][j] for j in use]))
    for name, group in (
        ('all', NAMES),
        ('DESI', ('BGS20', 'BGS', 'LRG1', 'LRG2', 'LRG+ELG')),
        ('BOSS', ('BOSS1', 'BOSS2')),
    ):
        G = [q for q in S if q[0] in group]
        both = sorted(set.intersection(*(set(q) for _, q, _ in G))) if G else []
        if len(both) < 2:
            continue
        w = np.array([1 / np.array(e) ** 2 for _, _, e in G])
        x = np.array([[q[h] for h in both] for _, q, _ in G])
        a = (x * w[:, None]).sum(0) / w.sum(0)
        print(
            '%-4s weighted by their errors, %2d simulations: growth %+.4f +- %.4f, stretch %+.4f +- %.4f'
            % (
                name,
                len(both),
                *(y for j in (0, 1) for y in (a[:, j].mean(), a[:, j].std(ddof=1) / len(a) ** 0.5)),
            )
        )


def chance(folder, out):
    import truth
    import universes
    from astropy.table import Table

    C = truth.chances(folder)
    M = {j: truth.Matter(folder, 0, z) for j, z in enumerate(truth.OUTPUTS)}
    for n in ('SDSS', 'BGS20', 'BOSS1', 'BOSS2'):  # the samples whose chance was learned in our own mocks
        for k in ('large', 'small'):
            R = []
            for lists in (folder, out):
                Q = []
                for v in range(4):
                    for c in ('NGC', 'SGC'):
                        f = '%s/mocks/r00/%04d/%s_%s_%s.fits' % (lists, v, n, c, k)
                        if not os.path.exists(f):
                            continue
                        t = Table.read(f)
                        t = t[np.asarray(t['clear'], bool)]
                        if not len(t):
                            continue
                        x = truth.xyz(t)
                        o = np.broadcast_to(truth.output(n, np.asarray(t['z'], 'f8')), len(t))
                        r = np.zeros((len(t), 2))
                        for j in np.unique(o):
                            m = M[j](x[o == j], frame=universes.frame(0, v))
                            r[o == j] = np.stack([m['rank%d' % truth.near(n)], m['delta20']], 1)
                        Q.append(np.stack([C[k][n](truth.clues(t)), r[:, 0] < 0.1, r[:, 1]], 1))
                p, y, d = np.concatenate(Q).T
                R += [
                    len(p),
                    p.mean(),
                    y.mean(),
                    (p * (1 - p)).sum() ** 0.5 / len(p),
                    d.mean(),
                    d.std() / len(d) ** 0.5,
                ]
            print(
                '%-6s %s voids in 4 mocks: published %6d, chance %.3f, truly empty %.3f (+- %.3f), matter within 20 Mpc/h %.4f (+- %.4f) | cleaned halos %6d, chance %.3f, truly empty %.3f (+- %.3f), matter %.4f (+- %.4f)'
                % (n, k, *R),
                flush=True,
            )


if __name__ == '__main__':
    {'fetch': fetch, 'weights': weights, 'vectors': vectors, 'read': read, 'chance': chance}[sys.argv[1]](
        *sys.argv[2:]
    )
