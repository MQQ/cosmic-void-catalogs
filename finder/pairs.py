"""Do two surveys see the same voids? Two samples that share no galaxy, on the sky that both cover, searched with the same smoothing length.

    python pairs.py fetch 0-9 /data                 the complete AbacusSummit mocks, from which stand-ins for BOSS are drawn
    python pairs.py real near,middle,far <work> /data     the real surveys      ->  /data/pairs/real/near_NGC.npz ...
    python pairs.py 7 near,middle,far <work> /data        AbacusSummit mock 7   ->  /data/pairs/0007/near_NGC.npz ...
    python pairs.py ez7 far <work> /data                  EZmock 7              ->  /data/pairs/ez0007/far_NGC.npz ...
    python pairs.py show /data
    python pairs.py where /data

close: DESI's galaxies of M_r = -20 to -19 and SDSS, whose sample ends at -20, z = 0.02 to 0.106. near: DESI's bright galaxies and BOSS, z = 0.2 to 0.4. middle: DESI's red galaxies and BOSS, 0.4 to 0.65. far: DESI's red and its emission-line galaxies, 0.8 to 1.1. flat: the same, but
each sample has lost its pattern on the sky: every patch of 1.8 degrees is given the number of galaxies that it should have. imaged: as far, but the mocks have DESI's weights against uneven imaging, as
the real survey does. weak: as far, but 4% of the mocks' galaxies are moved to random places, which lowers the agreement of the two maps by the 8% that the real survey lacks (fields.py).
Galaxies that BOSS has too are dropped from DESI's sample. In the mocks as many are dropped by chance, and BOSS is replaced by other galaxies of the same simulation, as many per redshift and on BOSS's
own sky. A void is found again when the other sample has one within 15 Mpc/h (close: 5.5). The galaxies are smoothed over 19 Mpc/h (close: 7).
"""

import os
import sys
import glob
import shutil
import numpy as np
from scipy.spatial import cKDTree
import surveys
import catalog
import mocks
from outline import Outline
from surveys import CAPS, pixel

PAIRS = {
    'close': ('FAINT', 'SDSS', 0.02, 0.106),
    'near': ('BGS', 'BOSS', 0.2, 0.4),
    'middle': ('LRG', 'BOSS', 0.4, 0.65),
    'far': ('LRG', 'ELG', 0.8, 1.1),
    'flat': ('LRG', 'ELG', 0.8, 1.1),
    'imaged': ('LRG', 'ELG', 0.8, 1.1),
    'weak': ('LRG', 'ELG', 0.8, 1.1),
}
SIGMA, NEAR = {'close': 7.0}, {'close': 5.5}  # otherwise 19 and 15 Mpc/h


def caps(pair):
    return CAPS[:1] if pair == 'close' else CAPS  # SDSS and DR1 have no usable common sky in the south


COMPLETE = {
    'LRG': 'dark/v4.2/mock%d/LRG_complete_%s_clustering.dat.fits',
    'BGS': 'bright/v1/mock%d/BGS_BRIGHT-21.5_complete_%s_clustering.dat.fits',
}
POOL = '/mocks/galaxies/complete_%04d_%s_%s.npy'


def fetch(folder, i):
    for k, f in COMPLETE.items():
        for c in CAPS:
            out = folder + POOL % (i, k, c)
            a, b = surveys.REACH[k]
            if not os.path.exists(out):
                d = mocks.read(
                    mocks.B + 'AbacusSummit/' + f % (i, c), '/dev/shm/complete%d' % i, ['RA', 'DEC', 'Z']
                )
                q = (d['Z'] > a) & (d['Z'] < b)
                np.save(out, np.stack([d[x][q] for x in ('RA', 'DEC', 'Z')]).astype('f4'))


def twins(a, b, sep=1.5, dz=0.003):
    """which galaxies of a does b have too: the same place within sep arcseconds, and the same redshift"""
    u = lambda g: surveys.xyz(g[0], g[1], np.ones(g.shape[1]))
    d, j = cKDTree(u(b)).query(u(a))
    return (d < np.radians(sep / 3600)) & (np.abs(a[2] - b[2][j]) < dz)


def cut(g, place):
    return g[:, place[pixel(g[0], g[1])] > 0]


def dilute(g, place, share, rng):
    """moves this share of the galaxies to random places of the same sky"""
    import healpy as hp

    k = np.flatnonzero(rng.random(g.shape[1]) < share)
    p = np.searchsorted(np.cumsum(place) / place.sum(), rng.random(len(k)))
    fine = 16
    n = hp.ring2nest(surveys.NS, p) * fine**2 + rng.integers(0, fine**2, len(k))
    g = g.copy()
    g[0][k], g[1][k] = hp.pix2ang(surveys.NS * fine, n, nest=True, lonlat=True)
    g[3][k] = 1.0
    return g


def samples(which, pair, work, folder):
    """writes both samples as small files, like those of the surveys"""
    a, b, z0, z1 = PAIRS[pair]
    real = lambda k, c: {
        q: v.astype('f8') if q in ('g', 'place') else v
        for q, v in np.load(folder + '/small/%s_%s.npz' % (k, c)).items()
    }
    A, B = [], []
    for n, c in enumerate(CAPS):
        sa, sb = real(a, c), real(b, c)
        ga, pa, gb, pb = sa['g'], sa['place'], sb['g'], sb['place']
        if which != 'real':
            w, i = (
                ('ez', int(which[2:]))
                if isinstance(which, str)
                else ('imaged' if pair == 'imaged' else 'abacus', which)
            )
            mock = lambda k: (
                (np.stack(mocks.like_sdss(folder, i)[0][n][:4]), mocks.like_sdss(folder, i)[1][n])
                if k == 'SDSS'
                else (
                    mocks.galaxies_of(w, i, k, folder)[n],
                    np.load(
                        folder
                        + '/mocks/skies/%s_%s.npz'
                        % ('ez' if w == 'ez' else 'abacus_%04d' % i, 'BGS20' if k == 'FAINT' else k)
                    )['place'][n].astype('f8'),
                )
            )
            ga, pa = mock(a)
            if b != 'BOSS':
                gb, pb = mock(b)
        both = (pa > 0) & (pb > 0)
        pa, pb = pa * both, pb * both
        ga, gb = cut(ga, pa), cut(gb, pb)
        if pair == 'flat':
            ga, gb = surveys.flatten(ga, pa, z0, z1), surveys.flatten(gb, pb, z0, z1)
        if pair == 'weak' and which != 'real':
            rng = np.random.default_rng([which, n])
            ga, gb = dilute(ga, pa, 0.04, rng), dilute(gb, pb, 0.04, rng)
        if b == 'SDSS':
            e = surveys.REACH[b]
            gb = gb[:, (gb[2] > e[0]) & (gb[2] < e[1])]
            ga = ga[:, (ga[2] > e[0]) & (ga[2] < e[1])]
            ga = ga[:, ~twins(ga, gb)]
        if b == 'BOSS' and which == 'real':
            ga = ga[:, ~twins(ga, gb)]
        elif b == 'BOSS':
            rng = np.random.default_rng([which, n, len(pair)])
            e = np.linspace(z0 - 0.1, z1 + 0.1, 41)
            mid = (e[1:] + e[:-1]) / 2
            h = lambda g: np.histogram(g[2], e)[0]
            own = cut(sa['g'], sa['place'] * both)
            ga = ga[
                :,
                rng.random(ga.shape[1])
                > np.interp(ga[2], mid, h(own[:, twins(own, gb)]) / np.maximum(h(own), 1)),
            ]  # as many as BOSS shares with the real sample
            pool = cut(np.load(folder + POOL % (which, a, c)).astype('f8'), pb)
            pool = pool[:, ~twins(pool, ga)]
            need = h(gb) / np.maximum(h(pool), 1)
            pool = pool[:, rng.random(pool.shape[1]) < np.interp(pool[2], mid, need)]
            inside = (mid > z0) & (mid < z1)
            print(
                '%s %s: BOSS needs %.2f to %.2f of the other galaxies'
                % (pair, c, need[inside].min(), need[inside].max()),
                flush=True,
            )
            gb = np.concatenate([pool, np.ones((1, pool.shape[1]))])
        A.append((ga, pa))
        B.append((gb, pb))
    surveys.save(work, a, [list(g) for g, _ in A], [p for _, p in A], surveys.halves())
    if b == 'BOSS' and which == 'real':
        for n, c in enumerate(CAPS):
            s = np.load(folder + '/small/BOSS_%s.npz' % c)
            np.savez(
                work + '/small/BOSS_%s.npz' % c,
                g=B[n][0].astype('f4'),
                place=B[n][1].astype('f4'),
                region=s['region'],
                dens=s['dens'],
            )
    else:
        surveys.save(
            work,
            b,
            [list(g) for g, _ in B],
            [p for _, p in B],
            surveys.halves() if b == 'ELG' else np.zeros(surveys.NPIX, 'u1'),
        )


def search(pair, cap, work):
    """the voids of both samples, 0 and 1, and around each of them the galaxies of its own sample and of the other one"""
    a, b, z0, z1 = PAIRS[pair]
    P = []
    out = {}
    for k in (a, b):
        surveys.SLICES[pair + k] = ([k], z0, z1)
        P.append(surveys.load(pair + k, cap, work))
    O = Outline(
        P[0].outline.sky & P[1].outline.sky, max(p.outline.r0 for p in P), min(p.outline.r1 for p in P)
    )
    for p in P:
        for x, w in (('g', 'wg'), ('r', 'wr')):
            q = getattr(p, x)
            d = np.sqrt((q**2).sum(1))
            k = (d > O.r0) & (d < O.r1)
            setattr(p, x, q[k])
            setattr(p, w, getattr(p, w)[k])
        p.outline = O
    for n, p in enumerate(P):
        s = SIGMA.get(pair, 19.0)
        v = catalog.ours(p, s, s)
        m = catalog.measure(P[1 - n], v['x'], s)
        out.update({'%s%d' % (k, n): q for k, q in v.items()})
        out.update({'other_%s%d' % (k, n): m[k] for k in m if k[0] in 'nwe'})
        out['density%d' % n] = len(p.g) / O.volume()
    return out


def main(which, pairs, work, folder):
    out = (
        folder
        + '/pairs/'
        + (
            which
            if which == 'real'
            else '%04d' % which if isinstance(which, int) else 'ez%04d' % int(which[2:])
        )
    )
    os.makedirs(out, exist_ok=True)
    M = None
    for pair in pairs:
        if all(os.path.exists(out + '/%s_%s.npz' % (pair, c)) for c in caps(pair)):
            continue
        w = work + '/%s_%s' % (which, pair)
        shutil.rmtree(w, ignore_errors=True)
        samples(which, pair, w, folder)
        for c in caps(pair):
            v = search(pair, c, w)
            if isinstance(which, int) and os.path.exists(folder + '/matter/ph%03d_z0.200_fine.npz' % which):
                import truth

                z = {'close': 0, 'near': 0, 'middle': 1}.get(pair, 2)
                M = M if M and M[0] == z else (z, truth.Matter(folder, which, truth.OUTPUTS[z]))
                v.update(
                    {
                        'rank%d' % n: M[1](v['x%d' % n])['rank%d' % (10 if pair == 'close' else 20)]
                        for n in (0, 1)
                    }
                )
            np.savez(out + '/%s_%s.tmp.npz' % (pair, c), **v)
            os.rename(out + '/%s_%s.tmp.npz' % (pair, c), out + '/%s_%s.npz' % (pair, c))
            print(
                which,
                pair,
                c,
                'voids',
                len(v['x0']),
                len(v['x1']),
                'clear',
                v['clear0'].sum(),
                v['clear1'].sum(),
                'galaxies per (Mpc/h)^3 %.2e %.2e' % (v['density0'], v['density1']),
                flush=True,
            )
        shutil.rmtree(w)


def again(a, b, pair):
    return cKDTree(b).query(a)[0] < NEAR.get(pair, 15.0)


def look(f, pair, g=None):
    """f: the voids of one survey or mock, both caps. Shares for both directions. g: another mock, for what chance alone gives"""
    r = []
    for n in (0, 1):
        get = lambda k: np.concatenate([q[k + str(n)] for q in f])
        ok = get('clear')
        hit = np.concatenate([again(q['x%d' % n], h['x%d' % (1 - n)], pair) for q, h in zip(f, g or f)])
        size = get('r_core')
        big = ok & (size > np.median(size[ok]))
        s = lambda k, m: get(k)[m]
        q = dict(
            voids=ok.sum(),
            again=hit[ok].mean(),
            again_big=hit[big].mean(),
            own=s('w20', ok).sum() / s('e20', ok).sum(),
            other=s('other_w20', ok).sum() / s('other_e20', ok).sum(),
            other_big=s('other_w20', big).sum() / s('other_e20', big).sum(),
        )
        if 'rank%d' % n in f[0]:
            t = get('rank') < 0.1
            q.update(
                empty=t[ok].mean(),
                empty_again=t[ok & hit].mean(),
                empty_alone=t[ok & ~hit].mean(),
                empty_big=t[big].mean(),
                empty_big_again=t[big & hit].mean(),
                empty_big_alone=t[big & ~hit].mean(),
            )
        r.append(q)
    return r


def show(folder):
    for pair, (a, b, z0, z1) in PAIRS.items():
        rd = lambda d, pair=pair: (
            [dict(np.load(d + '/%s_%s.npz' % (pair, c))) for c in caps(pair)]
            if all(os.path.exists(d + '/%s_%s.npz' % (pair, c)) for c in caps(pair))
            else None
        )
        real = rd(folder + '/pairs/real', 'far' if pair in ('imaged', 'weak') else pair)
        M, Z = (
            [m for m in (rd(d) for d in sorted(glob.glob(folder + '/pairs/' + w))) if m]
            for w in ('0*', 'ez*')
        )
        R = look(real, pair)
        S = [look(m, pair) for m in M]
        E = [look(m, pair) for m in Z]
        C = [look(m, pair, M[(i + 1) % len(M)]) for i, m in enumerate(M)] if len(M) > 1 else []
        print(
            '--- %s: %s and %s, z = %.2f to %.2f, %d AbacusSummit mocks, %d EZmocks'
            % (pair, a, b, z0, z1, len(M), len(Z))
        )
        for n in (0, 1):
            for k in R[n]:
                m, z = (np.array([s[n][k] for s in q], 'f8') for q in (S, E))
                print(
                    '  voids of %-4s %-10s real %8.3f' % ((a, b)[n], k, R[n][k])
                    + ('   mocks %8.3f +- %.3f' % (m.mean(), m.std(ddof=1)) if len(m) > 1 else '')
                    + ('   EZmocks %8.3f +- %.3f' % (z.mean(), z.std(ddof=1)) if len(z) > 1 else '')
                    + (
                        '   by chance %.3f' % np.mean([s[n][k] for s in C])
                        if C and k.startswith('again')
                        else ''
                    )
                )
            for k in (
                'empty',
                'empty_again',
                'empty_alone',
                'empty_big',
                'empty_big_again',
                'empty_big_alone',
            ):
                m = [s[n][k] for s in S if k in s[n]]
                if m:
                    print('  voids of %-4s %-16s mocks %.3f (%d)' % ((a, b)[n], k, np.mean(m), len(m)))


def where(folder):
    """the same by part of the sky and by redshift: does a difference from the mocks come from one place?"""

    def rows(d, pair, n):
        out = []
        for i, c in enumerate(caps(pair)):
            q = np.load(d + '/%s_%s.npz' % (pair, c))
            x = q['x%d' % n]
            ra, dec, z = surveys.sky(x)
            r = np.c_[
                np.full(len(x), i),
                surveys.north(ra, dec),
                z,
                again(x, q['x%d' % (1 - n)], pair),
                q['other_w20%d' % n],
                q['other_e20%d' % n],
                q['w20%d' % n],
                q['e20%d' % n],
            ]
            out.append(r[q['clear%d' % n]])
        return np.concatenate(out)

    for pair, (a, b, z0, z1) in PAIRS.items():
        if not os.path.exists(folder + '/pairs/real/%s_%s.npz' % (pair, caps(pair)[-1])):
            continue  # a test that exists for the mocks only
        D = sorted(
            d
            for d in glob.glob(folder + '/pairs/0*')
            if os.path.exists(d + '/%s_%s.npz' % (pair, caps(pair)[-1]))
        )
        e = np.linspace(z0, z1, 4)
        for n in (0, 1):
            R, M = rows(folder + '/pairs/real', pair, n), [rows(d, pair, n) for d in D]
            cuts = [
                ('all', lambda q: q[:, 0] > -1),
                ('NGC, north imaging', lambda q: q[:, 1] == 1),
                ('NGC, south imaging', lambda q: (q[:, 0] == 0) & (q[:, 1] == 0)),
                ('SGC', lambda q: q[:, 0] == 1),
            ] + [
                ('z %.2f to %.2f' % (u, v), lambda q, u=u, v=v: (q[:, 2] >= u) & (q[:, 2] < v))
                for u, v in zip(e[:-1], e[1:])
            ]
            for tag, c in cuts:
                R1, M1 = R[c(R)], [m[c(m)] for m in M]
                line = []
                if not len(R1):
                    continue
                for name, f in (
                    ('found again', lambda q: q[:, 3].mean()),
                    ("the other's galaxies", lambda q: q[:, 4].sum() / q[:, 5].sum()),
                    ('its own', lambda q: q[:, 6].sum() / q[:, 7].sum()),
                ):
                    v, m = f(R1), np.array([f(q) for q in M1])
                    line.append(
                        '%s %.3f, mocks %.3f +- %.3f (%+.1f)'
                        % (name, v, m.mean(), m.std(ddof=1), (v - m.mean()) / m.std(ddof=1))
                    )
                print(
                    '%-6s voids of %-4s %-19s %5d | ' % (pair, (a, b)[n], tag, len(R1)) + ' | '.join(line),
                    flush=True,
                )


if __name__ == '__main__':
    folder = sys.argv[-1]
    if sys.argv[1] == 'show':
        show(folder)
    elif sys.argv[1] == 'where':
        where(folder)
    elif sys.argv[1] == 'fetch':
        from concurrent.futures import ThreadPoolExecutor

        lo, hi = map(int, sys.argv[2].split('-'))
        with ThreadPoolExecutor(3) as ex:
            list(
                ex.map(lambda i: (fetch(folder, i), print('complete mock', i, flush=True)), range(lo, hi + 1))
            )
    else:
        main(
            int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1],
            sys.argv[2].split(','),
            sys.argv[3],
            folder,
        )
