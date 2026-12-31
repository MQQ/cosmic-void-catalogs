"""The figures of the cosmology tests, from the numbers of growth.py, cosmology.py, cross.py and supervoids.py.

RULER=r00 python figures_cosmology.py data/cosmology-v1.2 docs/figures"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import surveys
import growth
import cosmology
import stretch
from figures import save, BLUE, ORANGE, AQUA, INK, GREY

SOFT = '#52514e'
PALE = '#a9a8a3'
OLDV = '#c08d2f'
# what the galaxies themselves gave. DESI DR1 (arXiv:2411.12021, table 9, with BAO): redshift, growth over the standard model, stretch along over across. SDSS (arXiv:2007.08991, table III): redshift, f sigma8, D_M / r_d, D_H / r_d
DESI = np.array(
    [
        (0.295, 0.84, 0.19, 0.19, 0.967, 0.10, 0.076),
        (0.510, 1.16, 0.13, 0.13, 0.934, 0.036, 0.031),
        (0.706, 1.04, 0.11, 0.092, 1.037, 0.034, 0.034),
        (0.919, 0.997, 0.10, 0.084, 1.011, 0.029, 0.029),
    ]
)
SDSS = np.array(
    [
        (0.15, 0.53, 0.16, np.nan, np.nan, np.nan, np.nan),
        (0.38, 0.497, 0.045, 10.27, 0.15, 24.89, 0.58),
        (0.51, 0.459, 0.038, 13.38, 0.18, 22.43, 0.48),
        (0.70, 0.473, 0.041, 17.65, 0.30, 19.78, 0.46),
    ]
)
# earlier voids of SDSS, BOSS and eBOSS (arXiv:2205.06258, table 4): redshift, f sigma8, errors up and down, D_M / D_H, its error
VOIDS = np.array(
    [
        (0.15, 0.51, 0.16, 0.23, 0.156, 0.0075),
        (0.26, 0.44, 0.14, 0.16, 0.273, 0.008),
        (0.35, 0.33, 0.11, 0.11, 0.397, 0.009),
        (0.47, 0.53, 0.10, 0.10, 0.556, 0.011),
        (0.54, 0.64, 0.077, 0.077, 0.642, 0.012),
        (0.69, 0.356, 0.079, 0.079, 0.868, 0.017),
    ]
)
OLD = np.array(
    [(0.316, 0.43, 0.11, 0.09), (0.555, 0.34, 0.05, 0.05)]
)  # E_G of BOSS's galaxies with ACT and Planck (arXiv:2405.12795)
F_AP = np.vectorize(growth.F_AP)
survey = lambda n: BLUE if n[:3] in ('BGS', 'LRG') else ORANGE


def clean(a, grid='y'):
    a.tick_params(length=0)
    a.grid(axis=grid, c='#efeeea', lw=0.8)
    a.set_axisbelow(True)


def stretched(D, out):
    """what a stretched map and faster galaxies do to the squash of the stack, around DESI's small voids at z = 0.6 to 0.8. In steps of 6 Mpc/h"""
    G, S = np.load(D + '/growth_real.npz'), np.load(D + '/../v1.0/real/stacks.npz')
    k = 'LRG2|finer|'
    o = slice(48, 64)
    r = np.arange(16) * 6 + 3
    T = G[k + 'answers'][:, o]
    t = 0.05 * stretch.textbook(S, 'LRG2', 'small', step=2, far=16)
    e, v = 0.05 * T[1], 0.2 * T[0]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(13, 5.1), facecolor='white', gridspec_kw=dict(wspace=0.2, width_ratios=(1, 1.25))
    )
    a.axhline(0, c='#dddcd7', lw=1, zorder=0)
    a.plot(r, G[k + 'mean'][o], c=PALE, lw=2, zorder=1, label='Simulated surveys')
    a.errorbar(
        r,
        G[k + 'x'][o],
        G[k + 'std'][o],
        fmt='o',
        c=BLUE,
        ms=7,
        mec='white',
        mew=0.8,
        elinewidth=1.6,
        zorder=2,
        label='DESI DR1’s small voids, z = 0.6 to 0.8',
    )
    a.set_ylim(-0.012, 0.168)
    a.set_yticks((0, 0.05, 0.1, 0.15), ('0', '0.05', '0.10', '0.15'))
    a.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.01, 1.03), fontsize=11)
    a.set_title('How squashed the galaxies around voids look', loc='left', fontsize=13, color=INK, pad=12)
    a.set_ylabel('Squash along the line of sight (quadrupole)')
    b.axhline(0, c='#dddcd7', lw=1, zorder=0)
    b.fill_between(r, t, e, where=e >= t, interpolate=True, color=AQUA, alpha=0.13, lw=0, zorder=1)
    b.plot(r, t, '--', c=AQUA, lw=2, zorder=2)
    b.plot(r, e, c=AQUA, lw=2.6, zorder=3)
    b.plot(r, v, c=ORANGE, lw=2.6, zorder=3)
    b.text(
        33.2,
        -0.0535,
        'Map stretched by 5%,\nif the voids moved along:\nthe textbook',
        color=INK,
        fontsize=11,
        va='center',
    )
    b.plot((28.4, 32.4), (-0.0555, -0.0535), c=PALE, lw=1)
    b.text(
        36.2,
        -0.0215,
        'The same map, searched again:\nwhat is left for the test',
        color=INK,
        fontsize=11,
        va='center',
    )
    b.plot((30.6, 35.4), (-0.0185, -0.0205), c=PALE, lw=1)
    b.text(49, 0.0165, 'Galaxies 20% faster', color=INK, fontsize=11, va='center')
    b.plot((42.6, 48.2), (0.0135, 0.016), c=PALE, lw=1)
    b.text(23.4, -0.0365, 'hidden by\nthe finder', color='#00795f', fontsize=10.5, ha='center', va='center')
    b.set_ylim(-0.072, 0.0275)
    b.set_yticks((-0.06, -0.04, -0.02, 0, 0.02), ('−0.06', '−0.04', '−0.02', '0', '+0.02'))
    b.set_title('What would change it', loc='left', fontsize=13, color=INK, pad=12)
    b.set_ylabel('Change of the squash')
    [
        (
            clean(x),
            x.set_xlim(0, 84),
            x.set_xticks(range(0, 81, 20)),
            x.set_xlabel('Distance from the centre of the void, Mpc/h'),
        )
        for x in (a, b)
    ]
    plt.subplots_adjust(left=0.065, right=0.99, top=0.9, bottom=0.13)
    save(fig, out + '/void-stretch.png')


def growth_geometry(D, out):
    R = np.load(D + '/cosmology_results.npz')
    T = dict(zip(R['names'], R['table']))
    E = dict(zip(R['names'], R['errors'])) if 'errors' in R.files else {n: (t[6], t[4]) for n, t in T.items()}
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.3), facecolor='white', gridspec_kw=dict(wspace=0.2))
    z = np.linspace(0.02, 1.12, 111)
    a.plot(z, cosmology.fs8(z), c=PALE, lw=2, zorder=1)
    b.axhline(0, c=PALE, lw=2, zorder=1)
    q = dict(fmt='D', c=PALE, ms=5, mfc='white', mew=1.3, elinewidth=1.1, zorder=2)
    d = DESI
    s = cosmology.fs8(d[:, 0])
    a.errorbar(d[:, 0] + 0.012, d[:, 1] * s, (d[:, 3] * s, d[:, 2] * s), **q)
    a.errorbar(SDSS[:, 0] + 0.012, SDSS[:, 1], SDSS[:, 2], label='Galaxies, from their clustering', **q)
    b.errorbar(
        d[:, 0] + 0.012, 100 * (1 / d[:, 4] - 1), 100 * np.array([d[:, 5], d[:, 6]]) / d[:, 4] ** 2, **q
    )
    f = SDSS[:, 3] / SDSS[:, 5]
    b.errorbar(
        SDSS[1:, 0] + 0.012,
        100 * (f / F_AP(SDSS[:, 0]) - 1)[1:],
        (100 * f / F_AP(SDSS[:, 0]) * np.hypot(SDSS[:, 4] / SDSS[:, 3], SDSS[:, 6] / SDSS[:, 5]))[1:],
        **q,
    )
    v = VOIDS
    q.update(fmt='s', c=OLDV, mfc='white')
    a.errorbar(v[:, 0] - 0.012, v[:, 1], (v[:, 3], v[:, 2]), label='Earlier voids: SDSS, BOSS, eBOSS', **q)
    s = F_AP(v[:, 0])
    b.errorbar(v[:, 0] - 0.012, 100 * (v[:, 4] / s - 1), 100 * v[:, 5] / s, **q)
    for n, t in T.items():
        if n == 'SDSS':
            continue
        w = dict(fmt='o', c=survey(n), ms=8.5, mec='white', mew=0.8, elinewidth=1.8, zorder=3)
        a.errorbar(
            t[0], t[5], E[n][0], label={'BGS': 'DESI DR1’s voids', 'BOSS1': 'BOSS’s voids'}.get(n), **w
        )
        b.errorbar(t[0], 100 * t[3], 100 * E[n][1], **w)
    a.set_ylim(0.2, 0.74)
    b.set_ylim(-12.5, 14.5)
    [x.set_xlim(0.08, 1.08) for x in (a, b)]
    [x.set_xlabel('Redshift') for x in (a, b)]
    [clean(x) for x in (a, b)]
    b.set_yticks((-10, -5, 0, 5, 10), ('−10%', '−5%', '0', '+5%', '+10%'))
    a.set_title('Growth of structure, fσ₈', loc='left', fontsize=13, color=INK, pad=12)
    b.set_title('Stretch of the map against the standard model', loc='left', fontsize=13, color=INK, pad=12)
    a.text(0.832, cosmology.fs8(0.832) + 0.009, 'standard model', ha='center', va='bottom', color=GREY)
    b.text(0.832, 0.35, 'standard model', ha='center', va='bottom', color=GREY)
    h, l = a.get_legend_handles_labels()
    o = [
        l.index(k)
        for k in (
            'DESI DR1’s voids',
            'BOSS’s voids',
            'Earlier voids: SDSS, BOSS, eBOSS',
            'Galaxies, from their clustering',
        )
    ]
    fig.legend(
        [h[i] for i in o],
        [l[i] for i in o],
        frameon=False,
        ncol=5,
        loc='lower left',
        bbox_to_anchor=(0.04, 0),
        fontsize=11,
        columnspacing=1.6,
        handletextpad=0.4,
    )
    plt.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.19)
    save(fig, out + '/void-growth-geometry.png')


NAMES = (
    ('BGS', 'DESI, z 0.1 to 0.4'),
    ('LRG1', 'DESI, 0.4 to 0.6'),
    ('LRG2', 'DESI, 0.6 to 0.8'),
    ('LRG+ELG', 'DESI, 0.8 to 1.1'),
    ('BOSS1', 'BOSS, 0.2 to 0.5'),
    ('BOSS2', 'BOSS, 0.5 to 0.75'),
    ('DESI', 'All of DESI'),
    ('BOSS', 'All of BOSS'),
)


def lensing(D, out):
    P, K = np.load(D + '/cross_profile_kappa.npz'), np.load(D + '/cross_real_kappa.npz')
    fig, ax = plt.subplots(
        1, 3, figsize=(14, 5), facecolor='white', gridspec_kw=dict(wspace=0.12, width_ratios=(1, 1, 0.95))
    )
    x = P['R'][:21]
    for a, g, c in zip(ax, ('DESI', 'BOSS'), (BLUE, ORANGE)):
        y, w = [], []
        for m in ('planck', 'act'):
            t = '%s_%s_large_' % (m, g)
            X = P[t + 'mocks']
            y.append((P[t + 'real'][0] - X.mean(0))[:21])
            w.append(X.std(0, ddof=1)[:21] ** -2.0)
        y, w = np.array(y), np.array(w)
        v = (y * w).sum(0) / w.sum(0)
        s = w.sum(0) ** -0.5 * 1.15
        S = np.mean([P['%s_%s_large_simulated' % (m, g)] for m in ('planck', 'act')], 0)[
            :, :21
        ]  # the two maps share some of their noise, so a little more than if they were independent
        a.axhline(0, c='#dddcd7', lw=1, zorder=0)
        a.fill_between(
            x,
            1e3 * (S.mean(0) - S.std(0, ddof=1) / 10**0.5),
            1e3 * (S.mean(0) + S.std(0, ddof=1) / 10**0.5),
            color=PALE,
            alpha=0.35,
            lw=0,
            zorder=1,
        )
        a.plot(x, 1e3 * S.mean(0), c=PALE, lw=2, zorder=2, label='Simulations')
        a.errorbar(
            x,
            1e3 * v,
            1e3 * s,
            fmt='o',
            c=c,
            ms=6,
            mec='white',
            mew=0.7,
            elinewidth=1.4,
            zorder=3,
            label='Real voids, Planck and ACT',
        )
        a.set_ylim(-2.75, 1.05)
        a.set_xlim(-3, 123)
        clean(a)
        a.set_title(
            'Around the large voids of ' + ('DESI DR1' if g == 'DESI' else 'BOSS'),
            loc='left',
            fontsize=13,
            color=INK,
            pad=12,
        )
        a.legend(frameon=False, loc='lower right', fontsize=11)
        a.set_xlabel('Distance on the sky from the centre, Mpc/h')
    ax[1].set_yticklabels([])
    ax[0].set_ylabel('Bending of the CMB’s light (κ × 1000)')
    a = ax[2]
    a.axvline(1, c=PALE, lw=2, zorder=0)
    for i, (n, t) in enumerate(NAMES):
        v, s = K[n][:2]
        k = i + (i > 3) * 0.5 + (i > 5) * 0.5
        a.errorbar(
            v,
            -k,
            xerr=s,
            fmt='o',
            c=survey(n) if n != 'DESI' else BLUE,
            ms=9 if i > 5 else 7,
            mec='white',
            mew=0.8,
            elinewidth=2.4 if i > 5 else 1.5,
            zorder=3,
        )
        a.text(-1.12, -k, t, va='center', color=INK if i > 5 else SOFT, fontsize=11)
        a.text(
            2.08,
            -k,
            '%.2f ± %.2f' % (v, s),
            va='center',
            ha='right',
            color=INK if i > 5 else SOFT,
            fontsize=11,
        )
    a.set_xlim(-1.15, 2.1)
    a.set_ylim(-8.75, 0.8)
    a.set_yticks([])
    a.set_xticks((0.5, 1, 1.5), ('0.5', '1', '1.5'))
    a.set_xlabel('Lensing, simulations = 1')
    a.spines['left'].set_visible(False)
    clean(a, 'x')
    a.set_title('All our voids, large and small', loc='left', fontsize=13, color=INK, pad=12)
    plt.subplots_adjust(left=0.06, right=0.995, top=0.9, bottom=0.13)
    save(fig, out + '/void-lensing.png')


def gravity_cooling(D, out):
    R, I, S = (
        np.load(D + '/' + f)
        for f in ('cosmology_results.npz', 'cross_real_isw.npz', 'cross_supervoids_together.npz')
    )
    T = dict(zip(R['names'], R['table']))
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(13, 5.1), facecolor='white', gridspec_kw=dict(wspace=0.12, width_ratios=(1, 1.02))
    )
    z = np.linspace(0.02, 1.12, 111)
    std = lambda z: surveys.OM / cosmology.rate(z)
    a.plot(z, std(z), c=PALE, lw=2, zorder=1)
    a.errorbar(
        OLD[:, 0],
        OLD[:, 1],
        (OLD[:, 3], OLD[:, 2]),
        fmt='D',
        c=PALE,
        ms=5,
        mfc='white',
        mew=1.3,
        elinewidth=1.1,
        zorder=2,
        label='BOSS’s galaxies (Wenzl and others)',
    )
    for n in ('LRG1', 'LRG2', 'LRG+ELG', 'BOSS1', 'BOSS2'):
        q = R['G_' + n]
        g = std(T[n][0])
        a.errorbar(
            T[n][0],
            q[0] * g,
            ([(q[0] - q[1]) * g], [(q[2] - q[0]) * g]),
            fmt='o',
            c=survey(n),
            ms=8.5,
            mec='white',
            mew=0.8,
            elinewidth=1.8,
            zorder=3,
            label={'LRG1': 'DESI DR1’s voids', 'BOSS1': 'BOSS’s voids'}.get(n),
        )
    a.set_xlim(0.2, 1.08)
    a.set_ylim(0.1, 0.62)
    a.set_xlabel('Redshift')
    clean(a)
    a.set_title('Gravity: lensing over motions, E_G', loc='left', fontsize=13, color=INK, pad=12)
    a.text(
        0.832,
        float(np.ravel(std(0.832))[0]) + 0.008,
        'Einstein’s theory',
        ha='center',
        va='bottom',
        color=GREY,
    )
    a.legend(frameon=False, loc='upper right', fontsize=11, handletextpad=0.4)
    rows = [
        ('Ordinary voids', None),
        ('DESI DR1', I['DESI'][:2], BLUE),
        ('BOSS', I['BOSS'][:2], ORANGE),
        ('Supervoids', None),
        ('DESI DR1', S['DESI_all, by depth'][2:4], BLUE, S['DESI_all, by depth_each'][0]),
        ('BOSS', S['BOSS_all, by depth'][2:4], ORANGE, S['BOSS_all, by depth_each'][0]),
        ('BOSS and DES, earlier claim', (5.2, 1.6), PALE),
    ]
    k = 0
    b.axvline(1, c=PALE, lw=2, zorder=0)
    b.axvline(0, c='#dddcd7', lw=1, zorder=0)
    for r in rows:
        if r[1] is None:
            k += 0.35 * (k > 0)
            b.text(-11.3, -k, r[0], va='center', color=INK, fontsize=12, fontweight='bold')
        else:
            old = r[2] == PALE
            b.text(-11.3, -k, r[0], va='center', color=SOFT, fontsize=11.5)
            b.errorbar(
                r[1][0],
                -k,
                xerr=r[1][1],
                fmt='D' if old else 'o',
                c=r[2],
                mfc='white' if old else r[2],
                ms=6 if old else 8.5,
                mec=r[2] if old else 'white',
                mew=1.3 if old else 0.8,
                elinewidth=1.8,
                zorder=3,
            )
            b.plot(
                r[3] if len(r) > 3 else [],
                [-k - 0.3] * (len(r[3]) if len(r) > 3 else 0),
                '|',
                c=r[2],
                ms=7,
                mew=1.6,
            )
            b.text(
                10.6,
                -k,
                ('%.1f ± %.1f' % tuple(r[1])).replace('-', '−'),
                va='center',
                ha='right',
                color=SOFT,
                fontsize=11.5,
            )
        k += 1
    b.set_ylim(-k + 0.4, 0.7)
    b.set_xlim(-11.5, 10.7)
    b.set_yticks([])
    b.spines['left'].set_visible(False)
    b.set_xticks((-2, 0, 2, 4, 6), ('−2', '0', '2', '4', '6'))
    clean(b, 'x')
    b.set_xlabel('Cooling of the CMB, standard model = 1')
    b.set_title('Cooling of the CMB’s light', loc='left', fontsize=13, color=INK, pad=12)
    plt.subplots_adjust(left=0.05, right=0.995, top=0.9, bottom=0.13)
    save(fig, out + '/void-gravity-cooling.png')


if __name__ == '__main__':
    stretched(*sys.argv[1:3])
    growth_geometry(*sys.argv[1:3])
    lensing(*sys.argv[1:3])
    gravity_cooling(*sys.argv[1:3])
