"""The official mocks, as the same small files that surveys.py makes from the real surveys. catalog.py then runs on them unchanged.

On a small machine, once, into /data/mocks/galaxies and /data/mocks/skies:
    python mocks.py fetch ez 1 100 /data          DESI's EZmocks 1 to 100: positions, redshifts, weights
    python mocks.py fetch abacus 0 24 /data       DESI's AbacusSummit mocks, each with its own map of the sky
    python mocks.py fetch patchy 1 100 /data      BOSS mocks 1 to 100, out of their two large archives
    python mocks.py imaging 0 24 /data            DESI's own weights against uneven imaging for the AbacusSummit mocks. The real catalogs have them applied, the mocks' don't (see imaging)
    python mocks.py sky ez /data                  one map of the sky for all EZmocks, from the random points of mock 1 (also: sky patchy)
    python mocks.py bright 0 24 /data             for the AbacusSummit mocks: DESI's bright galaxies down to M_r = -20 (BGS20), and every bright galaxy near us as a stand-in for SDSS (NEAR)
    python mocks.py match /data                   after both: how bright a mock galaxy must be for the density of the real samples, and SDSS's sky as far as DESI's mocks reach (see match)
    python mocks.py true 0 24 /data               for the AbacusSummit mocks: each galaxy's redshift without its own motion
    python mocks.py complete 0 24 /data           all red and bright galaxies in DR1's area, observed or not, for the stand-in for BOSS. And once: mocks.py sky complete /data
    python mocks.py whole 0 24 /data              the same for the emission-line galaxies and for BGS20, into the folder WHOLE (100 MB each). For the mocks without DESI's choice of fibres (like_desi)
On the machine that finds the voids:
    python mocks.py small ez 17 <work> /data      ->  <work>/small/LRG_NGC.npz ...    (or: noise 1 <work> /data)

The expected density comes from each mock's own galaxies, as in the real surveys (surveys.save). 'noise' has the real surveys' sky, redshifts and noise, but no structure. 'thin' is an AbacusSummit mock with BOSS's density, 'cut' a BOSS mock on the smaller sky of 'thin', 'whole' an AbacusSummit mock as if DESI's fibres could reach every galaxy. 'c001' is another universe (universes.py). 'abacus-slow', 'thin-slow' and so on: see VARIANTS.
DESI's server refuses many downloads at once. Two at a time, with two connections each, are fine."""

import os
import sys
import shutil
import subprocess
import tarfile
import urllib.request
import time
import numpy as np
import healpy as hp
from surveys import (
    CAPS,
    NS,
    NPIX,
    REACH,
    EDGES,
    save,
    places,
    halves,
    pixel,
    weigh,
    count,
    shells,
    dist,
    redshift,
)

B = 'https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/mocks/'
P = 'https://data.sdss.org/sas/dr12/boss/lss/dr12_multidark_patchy_mocks/Patchy-Mocks-'
AB = lambda k, n: B + 'AbacusSummit/' + k + '/altmtl%d/mock%d/LSScats/' + n
EZ = lambda k, n: B + 'EZmock/' + k + '/v1/mock%d/' + n
FILES = {
    'abacus': {
        'LRG': AB('dark/v4.2', 'LRG'),
        'ELG': AB('dark/v4.2', 'ELG_LOPnotqso'),
        'BGS': AB('bright/v1', 'BGS_BRIGHT-21.5'),
    },
    'ez': {'LRG': EZ('dark', 'LRG_ffa'), 'ELG': EZ('dark', 'ELG_LOP_ffa'), 'BGS': EZ('bright', 'BGS_ffa')},
}


def fetch(url, folder):
    f = folder + '/' + '_'.join(url.split('/')[-4:])
    os.makedirs(folder, exist_ok=True)
    for i in range(12):
        if (
            subprocess.run(
                [
                    'aria2c',
                    '-q',
                    '-x',
                    '2',
                    '-s',
                    '2',
                    '-k',
                    '8M',
                    '-m',
                    '1',
                    '--file-allocation=none',
                    '--allow-overwrite=true',
                    '--auto-file-renaming=false',
                    '-d',
                    folder,
                    '-o',
                    os.path.basename(f),
                    url,
                ]
            ).returncode
            == 0
        ):
            return f
        time.sleep(30 * (i + 1))
    raise RuntimeError('no download: ' + url)


def read(url, work, col):
    import fitsio

    f = fetch(url, work)
    d = fitsio.read(f, columns=col)
    os.remove(f)
    return d


def galaxies(which, i, work, kind):
    return [
        read(
            FILES[which][kind].replace('%d', str(i)) + '_%s_clustering.dat.fits' % cap,
            work,
            ['TARGETID', 'RA', 'DEC', 'Z', 'WEIGHT'],
        )
        for cap in CAPS
    ]


def skies(which, i, work, kind, dat, files=1):
    """what each place on the sky weighs, for both caps, from this many files of random points"""
    d = np.concatenate(dat)
    return [
        sum(
            places(
                read(
                    FILES[which][kind].replace('%d', str(i)) + '_%s_%d_clustering.ran.fits' % (cap, j),
                    work,
                    ['RA', 'DEC', 'WEIGHT', 'TARGETID_DATA'],
                ),
                d,
                '%s %d %s %s' % (which, i, kind, cap),
            )
            for j in range(files)
        )
        for cap in CAPS
    ]


def fetch_desi(which, i, folder):
    work = '/dev/shm/%s%04d' % (which, i)
    os.makedirs(folder + '/mocks/galaxies', exist_ok=True)
    name = lambda k, cap: folder + '/mocks/galaxies/%s_%04d_%s_%s.npy' % (which, i, k, cap)
    sky = lambda k: folder + '/mocks/skies/%s_%04d_%s.npz' % (which, i, k)
    for k in ('BGS', 'LRG', 'ELG'):
        if os.path.exists(sky(k) if which == 'abacus' else name(k, 'SGC')):
            continue
        dat = galaxies(which, i, work, k)
        a, b = REACH[k]
        for cap, d in zip(CAPS, dat):
            q = (d['Z'] > a) & (d['Z'] < b)
            np.save(name(k, cap), np.stack([d[c][q] for c in ('RA', 'DEC', 'Z', 'WEIGHT')]).astype('f4'))
        if which == 'abacus':
            np.savez_compressed(sky(k), place=np.stack(skies(which, i, work, k, dat)).astype('f4'))
    shutil.rmtree(work, ignore_errors=True)
    return '%s %d' % (which, i)


def imaging(i, folder):
    """DESI corrects its galaxies for uneven imaging with weights that follow the density on the sky, and those also remove a part of the real pattern. The mocks have no uneven imaging, but DESI made the same
    weights for them. Kept in the order of the galaxies: a neural network for the emission-line galaxies, a linear fit for the others
    """
    work = '/dev/shm/imaging%d' % i
    for k in ('LRG', 'ELG'):
        for cap in CAPS:
            f = folder + '/mocks/galaxies/abacus_%04d_%s_%s' % (i, k, cap)
            if os.path.exists(f + '_imaging.npy'):
                continue
            c = 'WEIGHT_SN' if k == 'ELG' else 'WEIGHT_IMLIN'
            d = read(
                FILES['abacus'][k].replace('%d', str(i)) + '_%s_clustering.dat.fits' % cap,
                work,
                ['RA', 'DEC', 'Z', 'WEIGHT', 'WEIGHT_SYS', c],
            )
            a, b = REACH[k]
            d = d[(d['Z'] > a) & (d['Z'] < b)]
            g = np.load(f + '.npy')
            assert (
                g.shape[1] == len(d)
                and np.abs(g[0] - d['RA']).max() < 1e-3
                and np.abs(g[2] - d['Z']).max() < 1e-5
            )
            w = d[c].astype('f8')
            np.save(f + '_imaging.npy', (w / w.mean()).astype('f4'))
            print(
                '%d %s %s: scatter of the weights %.4f, of WEIGHT_SYS %.4f'
                % (i, k, cap, w.std() / w.mean(), d['WEIGHT_SYS'].std()),
                flush=True,
            )
    shutil.rmtree(work, ignore_errors=True)


LSS = B + 'AbacusSummit/%s/altmtl%d/mock%d/LSScats/'
FULL = {
    'LRG': ('dark/v4.2', 'LRG_full_HPmapcut.dat.fits'),
    'ELG': ('dark/v4.2', 'ELG_LOPnotqso_full_HPmapcut.dat.fits'),
    'BGS': ('bright/v1', 'BGS_BRIGHT_full_HPmapcut.dat.fits'),
}


def place_id(ra, dec):
    return (np.asarray(ra, 'f4').view('u4').astype('u8') << np.uint64(32)) | np.asarray(dec, 'f4').view(
        'u4'
    ).astype(
        'u8'
    )  # one number for one place on the sky


def cap_of(ra, dec):
    return (hp.Rotator(coord='CG')(np.asarray(ra, 'f8'), np.asarray(dec, 'f8'), lonlat=True)[1] < 0).astype(
        int
    )  # 0 north of the Milky Way, 1 south


def bright(i, folder):
    """DESI's bright galaxies down to M_r = FAINT and z < 0.24 (BGS20), chosen and weighted as in DESI's finished lists, which the mocks only have beyond z = 0.1. And every bright galaxy near us in
    DESI's whole footprint, observed or not, from the file that the mock starts from (NEAR): the stand-in for SDSS
    """
    work = '/dev/shm/bright%d' % i
    name = lambda k, cap: folder + '/mocks/galaxies/abacus_%04d_%s_%s.npy' % (i, k, cap)
    sky = folder + '/mocks/skies/abacus_%04d_BGS20.npz' % i
    if os.path.exists(sky):
        return
    base = LSS % ('bright/v1', i, i)
    d = read(
        base + 'BGS_BRIGHT_full_HPmapcut.dat.fits',
        work,
        [
            'TARGETID',
            'RA',
            'DEC',
            'R_MAG_ABS',
            'TRUEZ',
            'Z_not4clus',
            'ZWARN',
            'LOCATION_ASSIGNED',
            'FRACZ_TILELOCID',
            'NTILE',
        ],
    )
    q = place_id(d['RA'], d['DEC'])
    s = np.argsort(q)
    for (
        cap
    ) in (
        CAPS
    ):  # the redshift without the galaxy's own motion, for the sample above -21.5 that we have already
        g = np.load(name('BGS', cap))
        p = place_id(g[0], g[1])
        j = s[np.clip(np.searchsorted(q[s], p), 0, len(s) - 1)]
        ok = (q[j] == p) & np.isfinite(d['TRUEZ'][j])
        t = np.where(ok, d['TRUEZ'][j], g[2])
        np.save(name('BGS', cap).replace('.npy', '_true.npy'), t.astype('f4'))
        print(
            '%d BGS %s: true redshift known for %.5f, rms shift %.5f' % (i, cap, ok.mean(), (g[2] - t).std()),
            flush=True,
        )
    dat = [
        read(
            base + 'BGS_BRIGHT_%s_clustering.dat.fits' % cap,
            work,
            ['TARGETID', 'RA', 'DEC', 'Z', 'WEIGHT', 'WEIGHT_COMP', 'NTILE'],
        )
        for cap in CAPS
    ]
    o = np.concatenate(dat)
    f = np.array([np.median((o['WEIGHT'] / o['WEIGHT_COMP'])[o['NTILE'] == n]) for n in range(1, 5)])
    z = d['Z_not4clus']
    k = d['LOCATION_ASSIGNED'] & (d['ZWARN'] == 0)
    a, b = REACH['BGS20']
    far = d['TARGETID'][k & (z > 0.1) & (z < 0.5)]
    same = np.isin(far, o['TARGETID']).mean()
    assert same > 0.999 and abs(len(far) / len(o) - 1) < 0.001, (same, len(far), len(o))
    e = d[k & (z > a) & (z < b) & (d['R_MAG_ABS'] < FAINT)]
    w = f[e['NTILE'] - 1] / e['FRACZ_TILELOCID']
    c = cap_of(e['RA'], e['DEC'])
    for n, cap in enumerate(CAPS):
        np.save(
            name('BGS20', cap),
            np.stack(
                [e[x][c == n] for x in ('RA', 'DEC', 'Z_not4clus')]
                + [w[c == n]]
                + [e[x][c == n] for x in ('R_MAG_ABS', 'TRUEZ')]
            ).astype('f4'),
        )
    np.savez_compressed(
        sky,
        place=np.stack(
            [
                places(
                    read(
                        base + 'BGS_BRIGHT_%s_0_clustering.ran.fits' % cap,
                        work,
                        ['RA', 'DEC', 'WEIGHT', 'TARGETID_DATA'],
                    ),
                    o,
                    'abacus %d BGS20 %s' % (i, cap),
                )
                for cap in CAPS
            ]
        ).astype('f4'),
    )
    d = read(B + 'AbacusSummit/bright/v1/forFA%d.fits' % i, work, ['RA', 'DEC', 'RSDZ', 'R_MAG_ABS', 'TRUEZ'])
    d = d[(d['RSDZ'] > 0.01) & (d['RSDZ'] < 0.13) & (d['R_MAG_ABS'] < FAINT)]
    np.save(
        folder + '/mocks/galaxies/abacus_%04d_NEAR.npy' % i,
        np.stack([d[c] for c in ('RA', 'DEC', 'RSDZ', 'R_MAG_ABS', 'TRUEZ')]).astype('f4'),
    )
    shutil.rmtree(work, ignore_errors=True)
    print(
        '%d bright: %d galaxies in BGS20, %.5f of DESI\'s own beyond z = 0.1; %d near ones; factors by number of tiles %s'
        % (i, len(e), same, len(d), f.round(4)),
        flush=True,
    )


FAINT = -19.0  # what bright keeps


def true(i, folder):
    """the redshifts of the red and the emission-line galaxies without their own motion, in the order of the galaxies"""
    work = '/dev/shm/true%d' % i
    for k in ('LRG', 'ELG'):
        f = [folder + '/mocks/galaxies/abacus_%04d_%s_%s' % (i, k, cap) for cap in CAPS]
        if os.path.exists(f[1] + '_true.npy'):
            continue
        v, n = FULL[k]
        d = read(LSS % (v, i, i) + n, work, ['RA', 'DEC', 'TRUEZ'])
        q = place_id(d['RA'], d['DEC'])
        s = np.argsort(q)
        q = q[s]
        for x in f:
            g = np.load(x + '.npy')
            p = place_id(g[0], g[1])
            j = np.clip(np.searchsorted(q, p), 0, len(q) - 1)
            t = d['TRUEZ'][s[j]]
            ok = (q[j] == p) & np.isfinite(t)
            t = np.where(ok, t, g[2])
            print(
                '%s: true redshift known for %.5f, rms shift %.5f'
                % (os.path.basename(x), ok.mean(), (g[2] - t).std()),
                flush=True,
            )
            np.save(x + '_true.npy', t.astype('f4'))
    shutil.rmtree(work, ignore_errors=True)


def match(folder):
    """how bright a mock galaxy must be for the density of the real sample, one limit for all mocks, and the part of SDSS's sky that DESI's mocks reach"""
    import fitsio

    G = folder + '/mocks/galaxies/abacus_%04d_'
    ids = [i for i in range(25) if os.path.exists(folder + '/mocks/skies/abacus_%04d_BGS20.npz' % i)]
    near = [np.load(G % i + 'NEAR.npy') for i in ids]
    n = sum(
        np.bincount(hp.ang2pix(256, g[0], g[1], lonlat=True), minlength=12 * 256**2) for g in near
    ).astype('f8')
    cover = hp.ud_grade((n > 0.5 * np.median(n[n > 0])).astype('f8'), NS)
    real = [np.load(folder + '/small/SDSS_%s.npz' % c) for c in CAPS]
    place = np.stack([s['place'] * (cover > 0.5) for s in real])
    done = fitsio.read(folder + '/raw/sdss/lss_geometry.fits', columns=['FGOTMAIN'])['FGOTMAIN']
    r = np.concatenate(
        [fitsio.read(folder + '/raw/sdss/ran%d.fits' % i, columns=['RA', 'DEC', 'ILSS']) for i in range(10)]
    )
    f = done[r['ILSS']]
    p = pixel(r['RA'], r['DEC'])[f > 0.5]
    m = weigh(r['RA'][f > 0.5], r['DEC'][f > 0.5])
    done = np.where(m > 0, np.bincount(p, f[f > 0.5], NPIX) / np.maximum(m, 1), 0)
    full = np.median(real[0]['place'][real[0]['place'] > 0])
    want = (
        real[0]['dens'].max() * shells(REACH['SDSS']).sum() * place.sum() / full * 4 * np.pi / NPIX * len(ids)
    )
    mag = np.sort(
        np.concatenate(
            [
                g[3][
                    (place.sum(0)[pixel(g[0], g[1])] > 0)
                    & (g[2] > REACH['SDSS'][0])
                    & (g[2] < REACH['SDSS'][1])
                ]
                for g in near
            ]
        )
    )
    a = float(mag[int(want)])
    print(
        'SDSS: the mocks reach %.3f of its sky, mean completeness %.3f, limit %.3f'
        % (place.sum() / sum(s['place'].sum() for s in real), done[done > 0].mean(), a)
    )
    z = lambda g: (g[2] > 0.1) & (g[2] < 0.2)
    want = sum(
        q['g'][3][z(q['g'])].sum(dtype='f8')
        for q in (np.load(folder + '/small/BGS20_%s.npz' % c) for c in CAPS)
    ) * len(ids)
    g = np.concatenate(
        [q[3:5, z(q)] for q in (np.load(G % i + 'BGS20_%s.npy' % c) for i in ids for c in CAPS)], 1
    )
    o = np.argsort(g[1])
    b = float(g[1][o][np.searchsorted(np.cumsum(g[0][o], dtype='f8'), want)])
    print('BGS20: limit %.3f' % b)
    z = lambda g: (g[2] > 0.03) & (g[2] < 0.1)
    want = sum(
        q['g'][3][z(q['g'])].sum(dtype='f8')
        for q in (np.load(folder + '/small/FAINT_%s.npz' % c) for c in CAPS)
    ) * len(ids)
    g = np.concatenate(
        [
            q[3:5, z(q) & (q[4] >= b)]
            for q in (np.load(G % i + 'BGS20_%s.npy' % c) for i in ids for c in CAPS)
        ],
        1,
    )
    o = np.argsort(g[1])
    f = np.cumsum(g[0][o], dtype='f8')
    print('FAINT: the mocks have %.3f of the galaxies needed' % (f[-1] / want))
    f = float(g[1][o][min(np.searchsorted(f, want), len(o) - 1)])
    print('FAINT: %.3f to %.3f' % (b, f))
    np.savez_compressed(
        folder + '/mocks/skies/limits.npz',
        SDSS=a,
        BGS20=b,
        FAINT=f,
        place=place.astype('f4'),
        done=done.astype('f4'),
    )


def like_sdss(folder, i):
    """the mock galaxies near us in SDSS's sky, as dense as the real ones, a tenth of them lost at random as in the real survey and made up for by weights"""
    L = np.load(folder + '/mocks/skies/limits.npz')
    g = np.load(folder + '/mocks/galaxies/abacus_%04d_NEAR.npy' % i).astype('f8')
    p = pixel(g[0], g[1])
    k = (g[3] < L['SDSS']) & (np.random.default_rng([i, 7]).random(g.shape[1]) < L['done'][p])
    w = 1 / np.maximum(L['done'], 0.5)[p]
    return (
        [[g[0][q], g[1][q], g[2][q], w[q], g[4][q]] for q in (k & (m[p] > 0) for m in L['place'])],
        list(L['place'].astype('f8')),
        np.zeros(NPIX, 'u1'),
    )


def unclustered(folder, kind, i):
    """as many points as the real survey has galaxies (counted by their weights), drawn from its expected density"""
    out, place, drawn = [], [], []
    v = shells(REACH[kind])
    a, b = dist(np.array(REACH[kind]))
    for n, cap in enumerate(CAPS):
        s = np.load(folder + '/small/%s_%s.npz' % (kind, cap))
        w = s['g'][3].astype('f8')
        m = int(w.sum() ** 2 / (w**2).sum())
        rng = np.random.default_rng([i, ord(kind[0]) + 100 * (kind == 'BGS20'), n])
        sky, region = s['place'].astype('f8'), s['region']
        D = s['dens'] * v
        q = np.cumsum(sky * D.sum(1)[region])
        p = np.searchsorted(q, rng.random(m) * q[-1])
        ra, dec = hp.pix2ang(
            NS * 64, hp.ring2nest(NS, p) * 4096 + rng.integers(4096, size=m), nest=True, lonlat=True
        )  # a pixel, and a place inside it
        c = np.c_[np.zeros(len(D)), np.cumsum(D, 1)]
        d = np.zeros(m)
        u = rng.random(m)
        for r in range(len(D)):
            k = region[p] == r
            d[k] = np.interp(u[k] * c[r, -1], c[r], EDGES)
        out.append([ra, dec, redshift(np.clip(d, a + 0.01, b - 0.01)), np.ones(m)])
        place.append(sky)
        drawn.append(D * np.bincount(region, sky, len(D))[:, None])
    return out, place, region, drawn if kind == 'BOSS' else None


def complete(i, folder):
    """every red and every bright galaxy that DESI could have observed in the area of DR1, with the redshift without its own motion as well (_true). The stand-in for BOSS is drawn from these (like_boss)"""
    work = '/dev/shm/whole%d' % i
    for k, v, f in (('LRG', 'dark/v4.2', 'LRG'), ('BGS', 'bright/v1', 'BGS_BRIGHT-21.5')):
        out = [folder + '/mocks/galaxies/complete_%04d_%s_%s' % (i, k, c) for c in CAPS]
        a, b = REACH[k]
        if os.path.exists(out[1] + '_true.npy'):
            continue
        for x, c in zip(out, CAPS):
            if not os.path.exists(x + '.npy'):
                d = read(
                    B + 'AbacusSummit/%s/mock%d/%s_complete_%s_clustering.dat.fits' % (v, i, f, c),
                    work,
                    ['RA', 'DEC', 'Z'],
                )
                q = (d['Z'] > a) & (d['Z'] < b)
                np.save(x + '.npy', np.stack([d[y][q] for y in ('RA', 'DEC', 'Z')]).astype('f4'))
        d = read(B + 'AbacusSummit/%s/forFA%d.fits' % (v, i), work, ['RA', 'DEC', 'TRUEZ'])
        q = place_id(d['RA'], d['DEC'])
        s = np.argsort(q)
        q = q[s]
        for x in out:
            g = np.load(x + '.npy')
            p = place_id(g[0], g[1])
            j = np.clip(np.searchsorted(q, p), 0, len(q) - 1)
            t = d['TRUEZ'][s[j]]
            ok = (q[j] == p) & (np.abs(t - g[2]) < 0.03)
            t = np.where(ok, t, g[2])
            print(
                '%s: true redshift known for %.5f, rms shift %.5f'
                % (os.path.basename(x), ok.mean(), (g[2] - t).std()),
                flush=True,
            )
            np.save(x + '_true.npy', t.astype('f4'))
    shutil.rmtree(work, ignore_errors=True)


def whole(i, folder):
    """every emission-line galaxy that DESI could have observed in DR1's area, and every bright one down to the limit of BGS20 in the whole footprint"""
    work = '/dev/shm/every%d' % i
    name = lambda k, c: WHOLE + '/%04d_%s_%s.npy' % (i, k, c)
    os.makedirs(WHOLE, exist_ok=True)
    for c in CAPS:
        if not os.path.exists(name('ELG', c)):
            d = read(
                B + 'AbacusSummit/dark/v4.2/mock%d/ELG_LOP_complete_%s_clustering.dat.fits' % (i, c),
                work,
                ['RA', 'DEC', 'Z'],
            )
            q = (d['Z'] > REACH['ELG'][0]) & (d['Z'] < REACH['ELG'][1])
            np.save(name('ELG', c), np.stack([d[y][q] for y in ('RA', 'DEC', 'Z')]).astype('f4'))
    if not os.path.exists(name('BGS20', 'SGC')):
        d = read(B + 'AbacusSummit/bright/v1/forFA%d.fits' % i, work, ['RA', 'DEC', 'RSDZ', 'R_MAG_ABS'])
        a, b = REACH['BGS20']
        d = d[
            (d['RSDZ'] > a)
            & (d['RSDZ'] < b)
            & (d['R_MAG_ABS'] < float(np.load(folder + '/mocks/skies/limits.npz')['BGS20']))
        ]
        n = cap_of(d['RA'], d['DEC'])
        for j, c in enumerate(CAPS):
            np.save(name('BGS20', c), np.stack([d[y][n == j] for y in ('RA', 'DEC', 'RSDZ')]).astype('f4'))
    shutil.rmtree(work, ignore_errors=True)
    print(
        i,
        'whole:',
        {k: [np.load(name(k, c), mmap_mode='r').shape[1] for c in CAPS] for k in ('ELG', 'BGS20')},
        flush=True,
    )


WHOLE = os.environ.get('WHOLE', '/ram/whole')


def like_desi(folder, i, kind):
    """an AbacusSummit mock without DESI's choice of fibres: its galaxies, observed or not, thinned at random to the density that the mock's own list has at each redshift and each place on the sky, just as recipes.py thins the galaxies of our own surveys.
    i: the mock, plus 100 for a second draw"""
    draw, i = divmod(i, 100)
    dat = np.concatenate([x[2] for x in galaxies_of('abacus', i, kind, folder)])
    m = np.load(folder + '/mocks/skies/abacus_%04d_%s.npz' % (i, kind))['place'].astype('f8')
    m0 = m / np.median(m[m > 0])
    a, b = REACH[kind]
    e = np.linspace(a, b, 51)
    mid = (e[1:] + e[:-1]) / 2
    count_ = lambda z: np.convolve(np.pad(np.histogram(z, e)[0], 2, 'edge'), np.ones(5) / 5, 'valid')
    if kind == 'BGS20':
        cover = np.ones_like(m0)  # every galaxy of the footprint, without holes
    else:
        cover = np.load(folder + '/mocks/skies/complete_%s.npz' % kind)['place'].astype('f8')
        cover /= np.median(cover[cover > 0])
    X = [
        np.load(
            (
                WHOLE + '/%04d_%s_%s.npy'
                if kind in ('ELG', 'BGS20')
                else folder + '/mocks/galaxies/complete_%04d_%s_%s.npy'
            )
            % (i, kind, c)
        ).astype('f8')
        for c in CAPS
    ]
    P = [pixel(x[0], x[1]) for x in X]
    both = (m0 > 0) & (cover > 0.1)
    have = count_(np.concatenate([x[2][q[p]] for x, p, q in zip(X, P, both)])) / cover[both].sum()
    keep = count_(dat) / m0.sum() / np.maximum(have, 1e-9)
    out = []
    for n, (x, p) in enumerate(zip(X, P)):
        share = np.where(both[n], m0[n] / np.maximum(cover[n], 0.1), 0)[p] * np.interp(x[2], mid, keep)
        q = (
            (x[2] > a)
            & (x[2] < b)
            & (
                np.random.default_rng([i, n, ord(kind[0]) + 100 * (kind == 'BGS20'), draw]).random(len(p))
                < share
            )
        )
        out.append([*x[:, q], np.ones(q.sum())])
        print(
            'whole %d %s %s: %d galaxies, in the mock\'s own list %d; for %.4f of them there are too few'
            % (
                i,
                kind,
                CAPS[n],
                q.sum(),
                galaxies_of('abacus', i, kind, folder)[n].shape[1],
                np.maximum(share - 1, 0).sum() / share.sum(),
            ),
            flush=True,
        )
    return out, list(m)


def sky_complete(folder, files=6):
    """where these galaxies are: random points per pixel. The same area in every mock"""
    for k, v, f in (
        ('LRG', 'dark/v4.2', 'LRG'),
        ('BGS', 'bright/v1', 'BGS_BRIGHT-21.5'),
        ('ELG', 'dark/v4.2', 'ELG_LOP'),
    ):
        if os.path.exists(folder + '/mocks/skies/complete_%s.npz' % k):
            continue
        m = np.stack(
            [
                sum(
                    weigh(
                        *(lambda r: (r['RA'], r['DEC']))(
                            read(
                                B
                                + 'AbacusSummit/%s/mock0/%s_complete_%s_%d_clustering.ran.fits'
                                % (v, f, c, j),
                                '/dev/shm/whole_ran',
                                ['RA', 'DEC'],
                            )
                        )
                    )
                    for j in range(files)
                )
                for c in CAPS
            ]
        )
        np.savez_compressed(folder + '/mocks/skies/complete_%s.npz' % k, place=m.astype('f4'))
        print(k, 'random points per pixel', np.median(m[m > 0]), flush=True)


def shared(folder):
    """the sky that BOSS shares with the simulated galaxies: for both caps what each place weighs for the bright and for the red ones, in units of a typical place, and which places count"""
    c = [np.load(folder + '/mocks/skies/complete_%s.npz' % k)['place'].astype('f8') for k in ('BGS', 'LRG')]
    c = [m / np.median(m[m > 0]) for m in c]
    full = [np.load(folder + '/small/BOSS_%s.npz' % cap)['place'].astype('f8') for cap in CAPS]
    return c, [(full[n] > 0) & (c[0][n] > 0.1) & (c[1][n] > 0.1) for n in (0, 1)], full


def boss_cut(folder, i):
    """BOSS's own mock on the smaller sky of the stand-in. The sky changes the voids a little, their shapes most of all: with these lists that part can be told from the rest"""
    g = galaxies_of('patchy', i, 'BOSS', folder)
    s = np.load(folder + '/mocks/skies/patchy_BOSS.npz')['place'].astype('f8')
    both = shared(folder)[1]
    a, b = REACH['BOSS']
    return (
        [list(x[:, m[pixel(x[0], x[1])] & (x[2] > a) & (x[2] < b)]) for x, m in zip(g, both)],
        [p * m for p, m in zip(s, both)],
        halves(),
    )


def like_boss(folder, i, variant=''):
    """a stand-in for BOSS, whose own mocks come without matter and without the galaxies' true redshifts: DESI's bright galaxies below z = 0.4 and its red ones beyond, of the same simulation, thinned with distance to
    BOSS's density, on the sky that both have. Drawn from all galaxies, not only those that DESI observed: BOSS observed nearly all of its targets, while DESI's choice leaves its own pattern on the sky and in the voids. In a
    variant the same galaxies are kept, and more of them move in at the ends"""
    e = np.linspace(*REACH['BOSS'], 56)
    mid = (e[1:] + e[:-1]) / 2
    cover, common, sky = shared(folder)
    out, place = [], []
    for n, cap in enumerate(CAPS):
        c = [m[n] for m in cover]
        both = common[n]
        need = np.histogram(np.load(folder + '/small/BOSS_%s.npz' % cap)['g'][2], e)[0] / (
            sky[n].sum() / np.median(sky[n][sky[n] > 0])
        )
        parts = []
        place.append(c[1] * both)
        for m, k in enumerate(('BGS', 'LRG')):
            f = folder + '/mocks/galaxies/complete_%04d_%s_%s' % (i, k, cap)
            x = np.load(f + '.npy').astype('f8')
            z = x[2]
            p = pixel(x[0], x[1])
            q = both[p] & ((z < 0.4) if m == 0 else (z >= 0.4))
            have = np.histogram(z[q], e)[0] / (c[m] * both).sum()
            q &= np.random.default_rng([i, n, m]).random(len(z)) < np.interp(
                z, mid, need / np.maximum(have, 1e-9)
            )
            w = (c[1] / np.maximum(c[m], 1e-9))[p]
            parts.append(
                np.stack(
                    [
                        x[0],
                        x[1],
                        seen(variant, z, np.load(f + '_true.npy').astype('f8'), 'BOSS', i) if variant else z,
                        w,
                    ]
                )[:, q]
            )
            parts[-1][3] /= parts[-1][3].mean()
            if not variant:
                r = (have > 0) & (have < need)
                print(
                    'thin %d %s %s: too few galaxies in %d of %d redshift bins, at worst %.2f of what BOSS has'
                    % (
                        i,
                        cap,
                        ('bright', 'red')[m],
                        r.sum(),
                        (have > 0).sum(),
                        (have / np.maximum(need, 1e-9))[have > 0].min(),
                    ),
                    flush=True,
                )
        g = np.concatenate(parts, 1)
        out.append(list(g[:, (g[2] > REACH['BOSS'][0]) & (g[2] < REACH['BOSS'][1])]))
    return out, place, halves()


# An AbacusSummit mock with one thing changed, to see how the voids answer: abacus-slow, thin-tall and so on.
# v: the galaxies' own motions times this. om: seen in a flat universe with this matter density. eps: a map stretched along the line of sight by 1 + eps against across, so F_AP = D_M / D_H is 1 + eps times that of the
# assumed cosmology. wide: a map stretched the same way in all directions. hot: an extra random motion of every galaxy in km/s. weak: this share of the galaxies gets each other's redshifts, so the clustering is weaker
# early: for our own mocks of BOSS, with the part of the northern sky that was observed first, whose density changes with redshift in its own way (early.py)
VARIANTS = {
    '-slow': dict(v=0.8),
    '-fast': dict(v=1.2),
    '-still': dict(v=0.0),
    '-flat': dict(eps=-0.05),
    '-tall': dict(eps=0.05),
    '-wide': dict(iso=0.03),
    '-near': dict(iso=-0.03),
    '-weak': dict(weak=0.1),
    '-low': dict(om=0.27),
    '-high': dict(om=0.37),
    '-hot': dict(hot=200.0),
    '-early': dict(early=True),
}
PIVOT = {'ELG': 'LRG'}  # samples that share a map must be stretched about the same distance


def split(which):
    b, m, v = which.partition('-')
    return b, m + v


def seen(variant, z, true, kind, seed=0):
    """the redshifts of a mock's galaxies in one of the VARIANTS. In another universe the same map of galaxies has other redshifts and angles: the finder's map, which assumes surveys.OM, stretches"""
    from surveys import _z, cumulative_trapezoid

    q = VARIANTS[variant]
    z = true + q.get('v', 1.0) * (z - true)
    if 'hot' in q:
        z = z + np.random.default_rng([seed, 11]).normal(0, q['hot'] / 299792.458, len(z)) * (1 + z)
    if 'om' in q:
        z = np.interp(
            dist(z),
            np.r_[0, cumulative_trapezoid(2997.92458 / np.sqrt(q['om'] * (1 + _z) ** 3 + 1 - q['om']), _z)],
            _z,
        )
    if 'eps' in q:
        a, b = dist(np.array(REACH[PIVOT.get(kind, kind)]))
        d = dist(z)
        z = np.where(
            d > 0, redshift(np.sqrt(a * b) * (np.maximum(d, 1e-9) / np.sqrt(a * b)) ** (1 + q['eps'])), z
        )
    if 'iso' in q:
        d = dist(z)
        z = np.where(d > 0, redshift(np.maximum(d, 1e-9) * (1 + q['iso'])), z)
    return z


FILLED = {
    'SDSS': (0.01, 0.13),
    'BOSS': (0.1, 1.1),
}  # the mocks have galaxies for these beyond the ends of the sample


def span(variant, kind):
    """the redshifts between which the galaxies fill the map. Where a variant changes the map, the ends of the sample move with its galaxies, unless the mock has more of them beyond"""
    a, b = REACH[kind]
    if not {'eps', 'iso', 'om'} & set(VARIANTS.get(variant, {})):
        return a, b
    e = np.array(FILLED.get(kind, (a, b)))
    c, d = seen(variant, e, e, kind)
    return max(a, float(c)), min(b, float(d))


def weaken(which, i, g):
    """the variant weak, for the finished lists of both caps"""
    s = VARIANTS.get(split(which)[1], {}).get('weak', 0)
    for n, x in enumerate(g):
        if s:
            k = np.random.default_rng([i, n, 13]).random(len(x[2])) < s
            x[2] = np.array(x[2])
            x[2][k] = np.random.default_rng([i, n, 17]).permutation(x[2][k])
    return g


def galaxies_of(which, i, k, folder):
    """both caps of one mock. 'imaged' is an AbacusSummit mock with DESI's weights against uneven imaging, as the real survey has them"""
    which, variant = split(which)
    f = [
        folder
        + '/mocks/galaxies/%s_%04d_%s_%s'
        % ('abacus' if which == 'imaged' else which, i, 'BGS20' if k == 'FAINT' else k, cap)
        for cap in CAPS
    ]
    g = [np.load(x + '.npy').astype('f8') for x in f]
    if k in ('BGS20', 'FAINT'):
        b = np.load(folder + '/mocks/skies/limits.npz')
        g = [x[:, x[4] < b[k]] if k == 'BGS20' else x[:, (x[4] >= b['BGS20']) & (x[4] < b[k])] for x in g]
    if variant:
        for x, n in zip(g, f):
            t = x[5] if k == 'BGS20' else np.load(n + '_true.npy').astype('f8')
            x[2] = seen(
                variant, x[2], np.where(np.abs(t - x[2]) < 0.03, t, x[2]), k, i
            )  # a larger shift is a wrong match
    g = [x[:4] for x in g]
    if which == 'imaged' and k != 'BGS':
        for x, cap in zip(g, CAPS):
            x[3] *= np.load(folder + '/mocks/galaxies/abacus_%04d_%s_%s_imaging.npy' % (i, k, cap))
    return g


def small(which, i, work, folder, only=None):
    """only: some kinds of galaxies, not all"""
    base, variant = split(which)
    if base == 'thin':
        g, m, r = like_boss(folder, i, variant)
        return save(work, 'BOSS', weaken(which, i, g), m, r, reach=span(variant, 'BOSS'))
    if which == 'cut':
        return save(work, 'BOSS', *boss_cut(folder, i))
    if base == 'whole':
        for k in only or ('BGS20', 'BGS', 'LRG', 'ELG'):
            save(work, k, *like_desi(folder, i, k), halves())
        return
    if base[0] in 'rwud' and base[1:].isdigit():  # our own surveys (recipes.py)
        import recipes

        if variant == '-early':
            import early
            import surveys

            return save(
                work, 'BOSS', *early.region(folder, i, base, not surveys.FLAT), reach=recipes.SEEN['BOSS']
            )
        for k in only or recipes.SEEN:
            g, m, r = recipes.survey(base, i, folder, k, variant)
            save(work, k, weaken(which, i, g), m, r, reach=recipes.SEEN[k])
        return
    if base[:2] == 'c0':
        import universes

        for k in only or ['LRG']:
            g, m, r = universes.survey(base, i, folder, k, variant)
            save(work, k, weaken(which, i, g), m, r, reach=universes.SEEN[k])
        return
    if which == 'noise':
        for k in ('SDSS', 'BGS20', 'BGS', 'BOSS', 'LRG', 'ELG'):
            save(work, k, *unclustered(folder, k, i))
        return
    if base == 'abacus' and 'SDSS' in (only or ['SDSS']):
        g, m, r = like_sdss(folder, i)
        if variant:
            for x in g:
                x[2] = seen(variant, x[2], x[4], 'SDSS', i)
        a, b = REACH['SDSS']
        save(
            work,
            'SDSS',
            weaken(which, i, [[y[(x[2] > a) & (x[2] < b)] for y in x[:4]] for x in g]),
            m,
            r,
            reach=span(variant, 'SDSS'),
        )
    for k in (
        ('BOSS',)
        if which == 'patchy'
        else ('BGS20', 'BGS', 'LRG', 'ELG') if base == 'abacus' else ('BGS', 'LRG', 'ELG')
    ):
        if only and k not in only:
            continue
        g = galaxies_of(which, i, k, folder)
        s = np.load(
            folder
            + '/mocks/skies/%s_%s.npz' % ('abacus_%04d' % i if base in ('abacus', 'imaged') else which, k)
        )
        save(
            work,
            k,
            weaken(which, i, [list(x[:, (x[2] > REACH[k][0]) & (x[2] < REACH[k][1])]) for x in g]),
            list(s['place'].astype('f8')),
            s['region'] if which == 'patchy' else halves(),
            s['drawn'] if which == 'patchy' else None,
            span(variant, k),
        )


def _table(text):
    return np.fromstring(text, sep=' ').reshape(text.count(b'\n'), -1)


def fetch_patchy(a, b, folder):
    os.makedirs(folder + '/mocks/galaxies', exist_ok=True)
    for cap in CAPS:
        name = lambda i: folder + '/mocks/galaxies/patchy_%04d_BOSS_%s.npy' % (i, cap)
        left = {i for i in range(a, b + 1) if not os.path.exists(name(i))}
        if not left:
            continue
        with tarfile.open(
            fileobj=urllib.request.urlopen(P + 'DR12%s-COMPSAM_V6C.tar.gz' % cap), mode='r|gz'
        ) as t:
            for m in t:
                i = int(m.name.split('_')[-1].split('.')[0]) if m.isfile() and m.size > 1e6 else -1
                if i not in left:
                    continue
                d = _table(t.extractfile(m).read())
                k = (d[:, 6] > 0) & (d[:, 7] > 0)
                np.save(name(i), np.stack([d[k, 0], d[k, 1], d[k, 2], d[k, 7]]).astype('f4'))
                print(m.name, d.shape, 'kept %.3f' % k.mean(), flush=True)
                left.remove(i)
                if not left:
                    break


def sky_patchy(folder):
    """the regions of the real survey, and the mocks' random points in them"""
    region = np.load(folder + '/small/BOSS_NGC.npz')['region']
    place, drawn = [], []
    for cap in CAPS:
        with tarfile.open(
            fileobj=urllib.request.urlopen(P + 'Randoms-DR12%s-COMPSAM_V6C_x20.tar.gz' % cap), mode='r|gz'
        ) as t:
            for m in t:
                if m.isfile() and m.size > 1e6:
                    r = _table(t.extractfile(m).read())
        r = r[(r[:, 5] > 0) & (r[:, 6] > 0)]
        place.append(weigh(r[:, 0], r[:, 1], r[:, 6]))
        at = region[pixel(r[:, 0], r[:, 1])]
        drawn.append([count(r[at == j, 2], r[at == j, 6]) for j in range(region.max() + 1)])
        print(cap, len(r), 'random points; in the regions', np.bincount(at), flush=True)
    np.savez_compressed(
        folder + '/mocks/skies/patchy_BOSS.npz',
        place=np.stack(place).astype('f4'),
        region=region,
        drawn=np.array(drawn),
    )


if __name__ == '__main__':
    job, folder = sys.argv[1], sys.argv[-1]
    os.makedirs(folder + '/mocks/skies', exist_ok=True)
    t = time.time()
    if job == 'imaging':
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(4) as ex:
            list(ex.map(imaging, range(int(sys.argv[2]), int(sys.argv[3]) + 1), [folder] * 99))
    if job in ('bright', 'true', 'complete', 'whole'):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(2) as ex:
            list(
                ex.map(
                    dict(bright=bright, true=true, complete=complete, whole=whole)[job],
                    range(int(sys.argv[2]), int(sys.argv[3]) + 1),
                    [folder] * 99,
                )
            )
    if job == 'match':
        match(folder)
    if job == 'small':
        small(sys.argv[2], int(sys.argv[3]), sys.argv[4], folder)
    if job == 'fetch' and sys.argv[2] == 'patchy':
        fetch_patchy(int(sys.argv[3]), int(sys.argv[4]), folder)
    elif job == 'fetch':
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(2) as ex:
            for f in as_completed(
                [
                    ex.submit(fetch_desi, sys.argv[2], i, folder)
                    for i in range(int(sys.argv[3]), int(sys.argv[4]) + 1)
                ]
            ):
                print(f.exception() or f.result(), '%.0f s' % (time.time() - t), flush=True)
    if job == 'sky' and sys.argv[2] in ('patchy', 'complete'):
        dict(patchy=sky_patchy, complete=sky_complete)[sys.argv[2]](folder)
    elif job == 'sky':
        for k in ('LRG', 'ELG', 'BGS'):
            w = '/dev/shm/sky'
            np.savez_compressed(
                folder + '/mocks/skies/ez_%s.npz' % k,
                place=np.stack(skies('ez', 1, w, k, galaxies('ez', 1, w, k), 4)).astype('f4'),
            )
            print(k, '%.0f s' % (time.time() - t), flush=True)
