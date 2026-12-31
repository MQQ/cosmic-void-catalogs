"""The figures of the catalogs and their statistics.

python figures.py slab /data                              on the machine: the galaxies near the plane of the celestial equator -> /data/slab.npz
python figures.py draw data/v1.2 data/statistics-v1.2 finder/output/truth_learn.txt docs/figures
                                                          from the lists of version 1.2, slab.npz, results.npz (results.py) and compare.npz (compare.py)
"""

import re
import sys
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'],
        'font.size': 11.5,
        'text.color': '#191919',
        'axes.edgecolor': '#c9c8c3',
        'axes.labelcolor': '#52514e',
        'xtick.color': '#666666',
        'ytick.color': '#666666',
        'axes.spines.top': False,
        'axes.spines.right': False,
    }
)
BLUE, ORANGE, AQUA, INK, GREY = '#257de0', '#f47230', '#00b894', '#191919', '#666666'
STEPS = '#84b9f3', '#257de0', '#0e3d7e'
S = (
    ('BGS', 'DESI bright', 'z = 0.1 to 0.4'),
    ('LRG1', 'DESI red', 'z = 0.4 to 0.6'),
    ('LRG2', 'DESI red', 'z = 0.6 to 0.8'),
    ('LRG+ELG', 'DESI red and emission-line', 'z = 0.8 to 1.1'),
    ('BOSS1', 'BOSS', 'z = 0.2 to 0.5'),
    ('BOSS2', 'BOSS', 'z = 0.5 to 0.75'),
)


def save(fig, f):
    from PIL import Image

    fig.savefig(f, dpi=110)
    Image.open(f).convert('RGB').quantize(128, dither=Image.Dither.NONE).save(f, optimize=True)
    plt.close(fig)


def sizes_and_profiles(K, out):
    fig, ax = plt.subplots(
        2, 6, figsize=(16, 7.8), sharey='row', facecolor='white', gridspec_kw=dict(hspace=0.36, wspace=0.09)
    )
    e = K['edges']
    mid = np.sqrt(e[1:] * e[:-1])
    w = np.log(e[1:] / e[:-1])
    r = K['r']
    for j, (n, t, z) in enumerate(S):
        m, s = ('patchy', 'patchy') if n.startswith('BOSS') else ('abacus', 'ez')
        a, b = ax[:, j]
        for kind, c in (('small', AQUA), ('large', BLUE), ('vide', ORANGE)):
            d, u, sd = (
                K['%s|%s|real|sizes' % (n, kind)] / w,
                K['%s|%s|%s|sizes|mean' % (n, kind, m)] / w,
                K['%s|%s|%s|sizes|std' % (n, kind, s)] / w,
            )
            k = d * w * K['%s|%s|real|room' % (n, kind)] >= 5
            q = u * w * K['%s|%s|real|room' % (n, kind)] >= 5
            a.plot(mid[q], u[q], c=c, lw=2, zorder=2)
            a.errorbar(
                mid[k], d[k], sd[k], fmt='o', c=c, ms=4.6, mec='white', mew=0.6, elinewidth=1, zorder=3
            )
        a.set_xscale('log')
        a.set_yscale('log')
        a.set_xlim(11, 140)
        a.set_ylim(20, 4e4)
        a.set_xticks((20, 50, 100), ('20', '50', '100'))
        a.minorticks_off()
        a.set_yticks((100, 1000, 10000), ('100', '1,000', '10,000'))
        b.axhline(1, c='#dddcd7', lw=1, zorder=0)
        for g, c in enumerate(STEPS):
            d, u, sd = (
                K['%s|large|real|profile' % n][g],
                K['%s|large|%s|profile|mean' % (n, m)][g],
                K['%s|large|%s|profile|std' % (n, s)][g],
            )
            b.plot(r[:30], u[:30], c=c, lw=2, zorder=2)
            b.errorbar(
                r[:30], d[:30], sd[:30], fmt='o', c=c, ms=4.2, mec='white', mew=0.5, elinewidth=1, zorder=3
            )
        b.set_ylim(0, 1.5)
        b.set_xlim(0, 90)
        b.set_xticks((0, 30, 60))
        [a.text(0, y, q, transform=a.transAxes, color=c) for y, q, c in ((1.115, t, INK), (1.03, z, GREY))]
        [q.tick_params(length=0) for q in (a, b)]
    ax[0, 0].set_ylabel('Voids per (Gpc/h)³\nand per unit of ln(radius)')
    ax[1, 0].set_ylabel('Galaxies, mean = 1')
    fig.text(0.992, 0.512, 'Radius of the void, Mpc/h', ha='right', color='#52514e')
    fig.text(0.992, 0.022, 'Distance from the centre of the void, Mpc/h', ha='right', color='#52514e')
    a, b = ax[0, 0], ax[1, 0]
    [
        a.plot([], [], 'o-', c=c, ms=5, lw=2, label=t)
        for c, t in ((AQUA, 'Our small voids'), (BLUE, 'Our large voids'), (ORANGE, 'VIDE’s voids'))
    ]
    [
        b.plot([], [], 'o-', c=c, ms=5, lw=2, label=t)
        for c, t in zip(STEPS, ('The smallest of our large voids', 'the middle ones', 'the biggest'))
    ]
    q = dict(frameon=False, loc='lower left', ncol=3, fontsize=11, handlelength=1.6, columnspacing=1.6)
    fig.legend(*a.get_legend_handles_labels(), bbox_to_anchor=(0.05, 0.492), **q)
    fig.legend(*b.get_legend_handles_labels(), bbox_to_anchor=(0.05, 0.002), **q)
    fig.text(0.6, 0.512, 'Points: real survey. Lines: official mocks.', ha='center', color='#52514e')
    plt.subplots_adjust(left=0.06, right=0.992, top=0.915, bottom=0.1)
    save(fig, out + '/void-sizes-profiles.png')


def with_redshift(K, out):
    fig, a = plt.subplots(figsize=(10.5, 4.9), facecolor='white')
    Z = K['zbin']
    first = True
    for n, t, z in S:
        z0, z1 = {
            'BGS': (0.1, 0.4),
            'LRG1': (0.4, 0.6),
            'LRG2': (0.6, 0.8),
            'LRG+ELG': (0.8, 1.1),
            'BOSS1': (0.2, 0.5),
            'BOSS2': (0.5, 0.75),
        }[n]
        m, s = ('patchy', 'patchy') if n.startswith('BOSS') else ('abacus', 'ez')
        c = ORANGE if n.startswith('BOSS') else BLUE
        d, u, sd = (
            K['%s|large|real|even' % n],
            K['%s|large|%s|even|mean' % (n, m)],
            K['%s|large|%s|even|std' % (n, s)],
        )
        x = z0 + 0.025 + 0.05 * np.arange(len(d)) + (0.006 if c == ORANGE else -0.006)
        k = d > 0
        a.fill_between(x[k], (u - sd)[k], (u + sd)[k], color=c, alpha=0.16, lw=0, zorder=1)
        a.plot(
            x[k],
            d[k],
            'o',
            c=c,
            ms=7.5,
            mec='white',
            mew=0.8,
            zorder=3,
            label=('BOSS' if c == ORANGE else 'DESI DR1') if n in ('BGS', 'BOSS1') else None,
        )
    [
        a.text(x, 1010, t, ha='center', color=GREY)
        for x, t in ((0.25, 'bright galaxies'), (0.6, 'red galaxies'), (0.95, 'red and emission-line'))
    ]
    [a.axvline(x, c='#efeeea', lw=1, zorder=0) for x in (0.4, 0.8)]
    a.set_ylim(0, 1080)
    a.set_xlim(0.08, 1.12)
    a.set_xlabel('Redshift')
    a.set_ylabel('Large voids per (Gpc/h)³,\nall surveys at one galaxy density')
    a.tick_params(length=0)
    a.grid(axis='y', c='#efeeea', lw=0.8)
    a.set_axisbelow(True)
    a.fill_between([], [], color=GREY, alpha=0.2, lw=0, label='Official mocks, mean ± scatter')
    a.legend(frameon=False, loc='lower left', ncol=3, fontsize=11)
    plt.subplots_adjust(left=0.1, right=0.985, top=0.97, bottom=0.12)
    save(fig, out + '/voids-with-redshift.png')


def data_and_mocks(K, out):
    fig, ax = plt.subplots(
        2,
        6,
        figsize=(16, 7.2),
        sharex=True,
        sharey='row',
        facecolor='white',
        gridspec_kw=dict(height_ratios=(1.15, 1), hspace=0.12, wspace=0.09),
    )
    r = (np.arange(15) + 0.5) * 6
    for j, (n, t, z) in enumerate(S):
        d = K[n + '|large|real|profile']
        a, b = ax[:, j]
        a.axhline(1, c='#dddcd7', lw=1, zorder=0)
        b.axhline(0, c='#b9b8b3', lw=1, zorder=0)
        for w, c in (('ez', ORANGE), ('patchy', ORANGE), ('abacus', BLUE)):
            k = '%s|large|%s|profile' % (n, w)
            if k in K.files:
                u, e = K[k].mean(0), K[k].std(0, ddof=1)
                a.plot(r, u, c=c, lw=2, zorder=2)
                b.fill_between(r, 100 * (d - u - e), 100 * (d - u + e), color=c, alpha=0.16, lw=0, zorder=1)
                b.plot(r, 100 * (d - u), c=c, lw=2, zorder=3)
        a.plot(r, d, 'o', c=INK, ms=4.6, mec='white', mew=0.7, zorder=4)
        [a.text(0, y, q, transform=a.transAxes, color=c) for y, q, c in ((1.115, t, INK), (1.03, z, GREY))]
        a.set_ylim(0, 1.22)
        b.set_ylim(-4.6, 4.6)
        b.set_xlim(0, 90)
        b.set_xticks((0, 30, 60))
        [q.tick_params(length=0) for q in (a, b)]
    ax[0, 0].set_ylabel('Galaxies, mean = 1')
    ax[1, 0].set_ylabel('Real minus mocks,\nin % of the mean')
    fig.text(0.992, 0.025, 'Distance from the centre of the void, Mpc/h', ha='right', color='#52514e')
    a = ax[0, 0]
    a.plot([], [], 'o', c=INK, ms=5, label='Real survey')
    a.plot([], [], c=ORANGE, lw=2, label='Fast mocks')
    a.plot([], [], c=BLUE, lw=2, label='AbacusSummit mocks')
    fig.legend(
        *a.get_legend_handles_labels(),
        frameon=False,
        loc='lower left',
        bbox_to_anchor=(0.045, 0.003),
        ncol=3,
        fontsize=11,
        handlelength=1.4,
        columnspacing=1.6,
    )
    plt.subplots_adjust(left=0.055, right=0.992, top=0.9, bottom=0.1)
    save(fig, out + '/voids-data-mocks.png')


def chance(text, out):
    """from what truth.py learn printed: the chance given, and the share truly empty, in tenths"""
    P = {}
    for l in open(text):
        if l.startswith('---'):
            kind = l.split()[1]
        elif ' voids, truly empty' in l and ', from ' not in l[:40]:
            P.setdefault(kind, []).append(
                (
                    'near an edge' in l[:40],
                    np.array(
                        [[float(x) for x in q] for q in re.findall(r'(\d\.\d\d):(\d\.\d\d)', l)]
                    ).reshape(-1, 2),
                )
            )
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.7), sharey=True, facecolor='white')
    q = (0, 0.25, 0.5, 0.75, 1)
    pc = ('0', '25%', '50%', '75%', '100%')
    for a, (k, t) in zip(
        ax, (('large', 'Our large voids'), ('small', 'Our small voids'), ('vide', 'VIDE’s voids'))
    ):
        a.plot([0, 1], [0, 1], c='#b9b8b3', lw=1, zorder=0)
        for near, x in P[k]:
            a.plot(
                x[:, 0],
                x[:, 1],
                'o',
                ms=6,
                c='white' if near else BLUE,
                mec=BLUE if near else 'white',
                mew=1.4 if near else 0.8,
                zorder=2 if near else 3,
            )
        a.set_title(t, loc='left', fontsize=12.5)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.set_aspect('equal')
        a.set_xticks(q, pc)
        a.set_yticks(q, pc)
        a.tick_params(length=0)
        a.grid(c='#efeeea', lw=0.8)
        a.set_axisbelow(True)
    ax[1].set_xlabel('The chance that we give')
    ax[0].set_ylabel('Truly empty in mocks it had not seen')
    ax[0].plot([], [], 'o', c=BLUE, ms=6, label='Clear of the edges')
    ax[0].plot([], [], 'o', c='white', mec=BLUE, mew=1.4, ms=6, label='Near an edge')
    ax[0].legend(frameon=False, loc='upper left', fontsize=10.5, handletextpad=0.3)
    plt.subplots_adjust(left=0.065, right=0.97, top=0.92, bottom=0.13, wspace=0.14)
    save(fig, out + '/void-chance.png')


def slab(folder, thick=10.0):
    """the galaxies within so many Mpc/h of the plane of the celestial equator"""
    import surveys

    out = {}
    for n in surveys.SLICES:
        for c in surveys.CAPS:
            z0, z1 = surveys.SLICES[n][1:]
            q = np.concatenate(
                [np.load(folder + '/small/%s_%s.npz' % (k, c))['g'] for k in surveys.SLICES[n][0]], 1
            )
            q = q[:, (q[2] >= z0) & (q[2] < z1)]
            x = surveys.xyz(q[0], q[1], surveys.dist(q[2]))
            out['%s_%s' % (n, c)] = x[np.abs(x[:, 2]) < thick, :2].astype('f4')
    np.savez(folder + '/slab.npz', **out)


def slice_of_space(lists, galaxies, out):
    from astropy.table import Table
    from matplotlib.collections import EllipseCollection
    from matplotlib.colors import to_rgba
    from surveys import dist

    G = np.load(galaxies)
    T = Table.read(lists + '/real/large.fits')
    g = lambda c: np.asarray(T[c], 'f8')
    name = np.array([str(q).strip() for q in T['sample']])
    R, h, p, z = g('r_half'), g('z_mpch'), g('p_empty'), g('z')
    ok = np.asarray(T['clear']).astype(bool) & np.isfinite(R) & (np.abs(h) < R)
    ok &= ~((name == 'BGS') & (z < 0.24))
    blue, back, far = '#2a78d6', '#fcfcfb', float(dist(1.1))
    fig, ax = plt.subplots(
        1, 2, figsize=(16, 8.9), facecolor=back
    )  # DESI's nearest voids from its denser sample
    for a, title, names in (
        (ax[0], 'SDSS and BOSS', ('SDSS', 'BOSS1', 'BOSS2')),
        (ax[1], 'DESI DR1', ('BGS20', 'BGS', 'LRG1', 'LRG2', 'LRG+ELG')),
    ):
        a.set_facecolor(back)
        for n in names:
            for c in ('NGC', 'SGC'):
                q = G['%s_%s' % (n, c)]
                q = q[np.sqrt((q**2).sum(1)) > float(dist(0.24))] if n == 'BGS' else q
                q = q[::3] if n == 'BGS20' else q
                a.scatter(-q[:, 0], -q[:, 1], s=0.55, c='#7d7b75', lw=0, zorder=2, rasterized=True)
        k = np.flatnonzero(ok & np.isin(name, names))
        k = k[np.argsort(p[k])]
        c = 2 * np.sqrt(R[k] ** 2 - h[k] ** 2)
        f = np.tile(to_rgba(blue), (len(k), 1))
        f[:, 3] = 0.04 + 0.76 * p[k] ** 2
        a.add_collection(
            EllipseCollection(
                c,
                c,
                0 * c,
                units='x',
                offsets=np.c_[-g('x_mpch')[k], -g('y_mpch')[k]],
                offset_transform=a.transData,
                facecolor=f,
                edgecolor=blue,
                lw=0.6,
                zorder=3,
            )
        )
        for u in (0.2, 0.4, 0.6, 0.8, 1.1):
            r = float(dist(u))
            q = np.linspace(0, 2 * np.pi, 400)
            a.plot(r * np.cos(q), r * np.sin(q), c='#d9d8d3', lw=0.8, zorder=1)
            a.text(
                0,
                r,
                'z = %g' % u,
                ha='center',
                va='center',
                fontsize=10.5,
                color='#898781',
                zorder=5,
                bbox=dict(fc=back, ec='none', pad=1.2),
            )
        a.set_xlim(-1.03 * far, 1.03 * far)
        a.set_ylim(-1.03 * far, 1.03 * far)
        a.set_aspect('equal')
        a.axis('off')
        a.set_title(title, fontsize=16, loc='left', x=0.02, y=0.985)
        [
            a.text(
                1.045 * far * np.cos(q),
                1.045 * far * np.sin(q),
                w,
                ha=u,
                va='center',
                fontsize=10.5,
                color='#898781',
            )
            for q, w, u in (
                (np.radians(-40), 'RA 140°', 'left'),
                (np.radians(40), 'RA 220°', 'left'),
                (np.radians(140), 'RA 320°', 'right'),
                (np.radians(-140), 'RA 40°', 'right'),
            )
        ]
    [
        fig.text(0.02, y, t, fontsize=12.5, color='#52514e')
        for y, t in (
            (
                0.035,
                'Dots: galaxies within 10 Mpc/h of the plane of the celestial equator. Circles: where that plane cuts our large voids that are clear of the edges.',
            ),
            (0.012, 'The darker the blue, the higher the chance that the void is truly empty.'),
        )
    ]
    plt.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.075, wspace=0.01)
    save(fig, out + '/first-voids.png')


if __name__ == '__main__':
    if sys.argv[1] == 'slab':
        slab(sys.argv[2])
    if sys.argv[1] == 'draw':
        lists, stats, text, out = sys.argv[2:6]
        K = np.load(stats + '/results.npz')
        sizes_and_profiles(K, out)
        with_redshift(K, out)
        data_and_mocks(np.load(stats + '/compare.npz'), out)
        chance(text, out)
        slice_of_space(lists, stats + '/slab.npz', out)
