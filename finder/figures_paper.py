"""The figures of the paper (paper/figures/*.pdf), drawn for the page: vector graphics, 7.1 or 3.4 inches wide.

python figures_paper.py <cosmology> <statistics> <lists> <printed> paper/figures [names]
    cosmology: the numbers of growth.py, cosmology.py, cross.py and supervoids.py, such as data/cosmology-v1. statistics: results.npz, compare.npz and slab.npz. lists: the void lists, such as data/v1.0. printed: what truth.py learn printed
"""

import os
import re
import sys
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import surveys
import growth
import cosmology
import stretch
from figures import S as SIX
from figures_cosmology import DESI as GALAXIES, VOIDS, OLD, F_AP

plt.rcParams.update(
    {
        'font.family': ['Arial', 'DejaVu Sans'],
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic',
        'mathtext.bf': 'Arial:bold',
        'font.size': 7.5,
        'axes.linewidth': 0.6,
        'axes.labelsize': 7.5,
        'axes.titlesize': 7.8,
        'legend.fontsize': 7,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'axes.spines.top': True,
        'axes.spines.right': True,
        'axes.edgecolor': '#333333',
        'axes.labelcolor': '#191919',
        'xtick.color': '#333333',
        'ytick.color': '#333333',
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.6,
        'ytick.major.size': 2.6,
        'pdf.fonttype': 42,
        'legend.frameon': False,
        'legend.handletextpad': 0.4,
        'axes.titlepad': 4,
    }
)
BLUE, ORANGE, AQUA, INK, GREY, PALE, LINE = (
    '#1f6fd0',
    '#e8601c',
    '#00977a',
    '#191919',
    '#5f5e5a',
    '#a3a29d',
    '#d5d4cf',
)
STEPS = '#7fb0ef', '#1f6fd0', '#0d3870'
WIDE, SLIM = 7.1, 3.4
MPC = r'$h^{-1}\,$Mpc'
look = lambda n: (
    (BLUE, 'o') if n[:3] in ('BGS', 'LRG', 'DES') else (ORANGE, 's') if n.startswith('BOSS') else (AQUA, '^')
)
RANGE = {
    'SDSS': 'z = 0.02–0.11',
    'BGS20': '0.02–0.24',
    'BGS': '0.1–0.4',
    'BOSS1': '0.2–0.5',
    'BOSS2': '0.5–0.75',
    'LRG1': '0.4–0.6',
    'LRG2': '0.6–0.8',
    'LRG+ELG': '0.8–1.1',
}


def save(fig, out, name):
    fig.savefig(out + '/' + name + '.pdf', dpi=500, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(name, '%.0f kB' % (os.path.getsize(out + '/' + name + '.pdf') / 1e3))


def tag(a, t, x=0.04, y=0.93, **k):
    a.text(x, y, t, transform=a.transAxes, va='top', **k)


def slice_(P, out):
    """all three surveys in the plane of the celestial equator"""
    from astropy.table import Table
    from matplotlib.collections import EllipseCollection
    from matplotlib.colors import to_rgba
    from surveys import dist

    G = np.load(P.stats + '/slab.npz')
    T = Table.read(P.lists + '/real/large.fits')
    g = lambda c: np.asarray(T[c], 'f8')
    name = np.array([str(q).strip() for q in T['sample']])
    R, h, p, z = g('r_half'), g('z_mpch'), g('p_empty'), g('z')
    ok = np.asarray(T['clear']).astype(bool) & np.isfinite(R) & (np.abs(h) < R)
    ok &= ~((name == 'BGS') & (z < 0.24))
    far = float(dist(1.1))
    fig, ax = plt.subplots(1, 2, figsize=(WIDE, 3.62))
    for a, title, names in (
        (ax[0], 'SDSS and BOSS', ('SDSS', 'BOSS1', 'BOSS2')),
        (ax[1], 'DESI DR1', ('BGS20', 'BGS', 'LRG1', 'LRG2', 'LRG+ELG')),
    ):
        for n in names:
            for c in ('NGC', 'SGC'):
                q = G['%s_%s' % (n, c)]
                q = q[np.sqrt((q**2).sum(1)) > float(dist(0.24))] if n == 'BGS' else q
                q = q[::3] if n == 'BGS20' else q
                a.scatter(-q[:, 0], -q[:, 1], s=0.11, c='#6f6d67', lw=0, zorder=2, rasterized=True)
        k = np.flatnonzero(ok & np.isin(name, names))
        k = k[np.argsort(p[k])]
        c = 2 * np.sqrt(R[k] ** 2 - h[k] ** 2)
        f = np.tile(to_rgba(BLUE), (len(k), 1))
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
                edgecolor=BLUE,
                lw=0.5,
                zorder=3,
            )
        )
        for u in (0.2, 0.4, 0.6, 0.8, 1.1):
            r = float(dist(u))
            q = np.linspace(0, 2 * np.pi, 400)
            a.plot(r * np.cos(q), r * np.sin(q), c=LINE, lw=0.5, zorder=1)
            a.text(
                0,
                r,
                '$z$ = %g' % u,
                ha='center',
                va='center',
                fontsize=6.5,
                color=GREY,
                zorder=5,
                bbox=dict(fc='white', ec='none', pad=0.8),
            )
        a.set_xlim(-1.03 * far, 1.03 * far)
        a.set_ylim(-1.03 * far, 1.03 * far)
        a.set_aspect('equal')
        a.axis('off')
        a.set_title(title, loc='left', x=0.02, y=0.97)
        [
            a.text(
                1.05 * far * np.cos(q), 1.05 * far * np.sin(q), w, ha=u, va='center', fontsize=6.5, color=GREY
            )
            for q, w, u in (
                (np.radians(-40), 'R.A. 140°', 'left'),
                (np.radians(40), '220°', 'left'),
                (np.radians(140), '320°', 'right'),
                (np.radians(-140), '40°', 'right'),
            )
        ]
    plt.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.01, wspace=0.06)
    save(fig, out, 'slice')


def chance(P, out, many=3000, least=100):
    """top: single voids of simulations that the model had not seen, the probability that each one got against the matter that is really around it. Middle: how many voids have which probability, in these simulations, truly empty or not, and
    in the real surveys. Bottom: the share of truly empty voids in each tenth of the probability, sample by sample, with counting errors (the scatter from simulation to simulation is as large, chance_voids.py)
    """
    from astropy.table import Table

    C = np.load(P.stats + '/chance_voids.npz')
    names = [str(x) for x in C['names']]
    rng = np.random.default_rng(1)
    DARK, LIGHT = '#2b2b2a', '#b3b1aa'
    e = np.linspace(0, 1, 26)
    mid = (e[1:] + e[:-1]) / 2
    fig, ax = plt.subplots(
        3,
        3,
        figsize=(WIDE, 5.2),
        sharex=True,
        sharey='row',
        gridspec_kw=dict(wspace=0.06, hspace=0.09, height_ratios=(1.2, 0.55, 1.25)),
    )
    for (a, b, c), k, t in zip(ax.T, ('large', 'small', 'vide'), ('Large voids', 'Small voids', 'VIDE')):
        T = Table.read(P.lists + '/real/%s.fits' % k)
        ok = np.asarray(T['clear']).astype(bool)
        real = np.asarray(T['p_empty'], 'f8')[ok]
        n = np.array([str(x).strip() for x in T['sample']])[ok]
        s, p, m = C[k + '|sample'], C[k + '|chance'].astype('f8'), C[k + '|rank']
        true = m < 0.1
        w = np.array([(n == x).sum() / max((s == i).sum(), 1) for i, x in enumerate(names)])[s]
        w /= w.sum()  # the simulated voids in the proportions of the real samples
        j = rng.choice(len(p), many, False, w)
        a.scatter(p[j], 100 * m[j], s=1.5, c=np.where(true[j], DARK, LIGHT), lw=0, zorder=2)
        a.axhline(10, c=INK, lw=0.7, ls=(0, (4, 2)), zorder=4)
        a.set_title(t, loc='left')
        h = lambda v, u: 100 * np.histogram(v, e, weights=u)[0]
        b.stairs(h(p, w), e, fill=True, color=LIGHT, lw=0)
        b.stairs(h(p[true], w[true]), e, fill=True, color=DARK, lw=0)
        b.plot(
            mid,
            h(real, np.full(len(real), 1 / len(real))),
            'o',
            c=INK,
            ms=2.3,
            mec='white',
            mew=0.4,
            zorder=3,
        )
        c.plot((0, 1), (0, 1), c=PALE, lw=0.8, zorder=1)
        rows = []
        for i, x in enumerate(names):
            q = s == i
            g = np.minimum((10 * p[q]).astype(int), 9)
            u = np.bincount(g, minlength=10)
            f = u >= least
            o, y = np.bincount(g, p[q], 10)[f] / u[f], np.bincount(g, true[q], 10)[f] / u[f]
            rows.append((np.sqrt(y * (1 - y) / u[f]).mean(), x, o, y, np.sqrt(y * (1 - y) / u[f])))
        for z, (_, x, o, y, d) in enumerate(sorted(rows, key=lambda v: -v[0])):
            c.errorbar(
                o,
                y,
                d,
                fmt=look(x)[1],
                c=look(x)[0],
                ms=2.7,
                mec='white',
                mew=0.3,
                elinewidth=0.7,
                zorder=3 + z,
            )  # the most certain ones on top
        low = p < 0.1
        print(
            '%s: %d simulated voids, %d dots; below 0.1: %.1f%% of the real voids, %.1f%% of the simulated ones, of which %.1f%% are truly empty (predicted %.1f%%)'
            % (
                k,
                len(p),
                many,
                100 * (real < 0.1).mean(),
                100 * w[low].sum(),
                100 * w[low & true].sum() / w[low].sum(),
                100 * (w * p)[low].sum() / w[low].sum(),
            )
        )
    a, b, c = ax[:, 0]
    a.set_yscale('log')
    a.set_ylim(0.01, 130)
    a.set_yticks((0.01, 0.1, 1, 10, 100), ('0.01', '0.1', '1', '10', '100'))
    a.minorticks_off()
    [
        a.plot([], [], 'o', c=v, ms=3, mew=0, label=l)
        for v, l in ((LIGHT, 'not truly empty'), (DARK, 'truly empty'))
    ]
    a.legend(loc='lower left', labelspacing=0.2, fontsize=6.5, handlelength=1.2)
    c.set_xlim(0, 1)
    c.set_ylim(0, 1)
    c.set_xticks(np.arange(6) / 5, ('0', '0.2', '0.4', '0.6', '0.8', '1'))
    c.set_yticks(np.arange(6) / 5, ('0', '0.2', '0.4', '0.6', '0.8', '1'))
    b.stairs([0], [0, 0], fill=True, color=LIGHT, label='simulated, not truly empty')
    b.stairs([0], [0, 0], fill=True, color=DARK, label='simulated, truly empty')
    b.plot([], [], 'o', c=INK, ms=2.3, mec='white', mew=0.4, label='real surveys')
    b.set_ylim(0)
    b.set_yticks((0, 10, 20))
    b.legend(loc='upper left', labelspacing=0.2, fontsize=6.5, handlelength=1.2)
    for v, m, l in ((BLUE, 'o', 'DESI'), (ORANGE, 's', 'BOSS'), (AQUA, '^', 'SDSS')):
        c.errorbar([], [], [], fmt=m, c=v, ms=2.7, mec='white', mew=0.3, elinewidth=0.7, label=l)
    c.legend(loc='upper left', labelspacing=0.25)
    a.set_ylabel('Places with less matter (%)')
    b.set_ylabel('Voids (%)')
    c.set_ylabel('Share that is truly empty')
    ax[2, 1].set_xlabel(r'Probability $p_{\rm empty}$ of a void')
    [x.yaxis.set_label_coords(-0.135, 0.5) for x in (a, b, c)]
    save(fig, out, 'chance')


def sizes(P, out):
    """how many voids there are of each size, the galaxies around the large ones by size, and the same for all large voids, real minus simulated"""
    K, C = np.load(P.stats + '/results.npz'), np.load(P.stats + '/compare.npz')
    e = K['edges']
    mid = np.sqrt(e[1:] * e[:-1])
    w = np.log(e[1:] / e[:-1])
    r = K['r']
    far = (np.arange(15) + 0.5) * 6
    q = dict(left=0.068, right=0.997, wspace=0.06)
    fig = plt.figure(figsize=(WIDE, 5.05))
    up = fig.add_gridspec(1, 6, top=0.963, bottom=0.705, **q)
    low = fig.add_gridspec(2, 6, top=0.612, bottom=0.076, hspace=0.05, height_ratios=(1.25, 1), **q)
    ax = np.array([[fig.add_subplot(g[i, j]) for j in range(6)] for g, i in ((up, 0), (low, 0), (low, 1))])
    for j, (n, t, z) in enumerate(SIX):
        m, s = ('patchy', 'patchy') if n.startswith('BOSS') else ('abacus', 'ez')
        a, b, c0 = ax[:, j]
        for kind, c, y, l in (
            ('small', AQUA, '^', '--'),
            ('large', BLUE, 'o', '-'),
            ('vide', ORANGE, 's', ':'),
        ):
            d, u, sd = (
                K['%s|%s|real|sizes' % (n, kind)] / w,
                K['%s|%s|%s|sizes|mean' % (n, kind, m)] / w,
                K['%s|%s|%s|sizes|std' % (n, kind, s)] / w,
            )
            k = d * w * K['%s|%s|real|room' % (n, kind)] >= 5
            o = u * w * K['%s|%s|real|room' % (n, kind)] >= 5
            a.plot(mid[o], u[o], l, c=c, lw=1, zorder=2)
            a.errorbar(
                mid[k], d[k], sd[k], fmt=y, c=c, ms=2.8, mec='white', mew=0.3, elinewidth=0.6, zorder=3
            )
        a.set_xscale('log')
        a.set_yscale('log')
        a.set_xlim(11, 140)
        a.set_ylim(20, 4e4)
        a.minorticks_off()
        a.set_xticks((20, 50, 100), ('20', '50', '100'))
        a.set_yticks((100, 1000, 10000))
        a.set_title(n, loc='left')
        tag(
            a,
            z.replace(' to ', '–').replace('z = ', '$z$ = '),
            0.95,
            0.95,
            ha='right',
            color=GREY,
            fontsize=6.5,
        )
        b.axhline(1, c=LINE, lw=0.6, zorder=0)
        c0.axhline(0, c=PALE, lw=0.6, zorder=0)
        for g, (c, y, l) in enumerate(zip(STEPS, '^os', (':', '--', '-'))):
            d, u, sd = (
                K['%s|large|real|profile' % n][g],
                K['%s|large|%s|profile|mean' % (n, m)][g],
                K['%s|large|%s|profile|std' % (n, s)][g],
            )
            b.plot(r[:30], u[:30], l, c=c, lw=1, zorder=2)
            b.errorbar(
                r[:30], d[:30], sd[:30], fmt=y, c=c, ms=2.2, mec='white', mew=0.2, elinewidth=0.5, zorder=3
            )
        d = C[n + '|large|real|profile']
        for v, c, l in (('ez', ORANGE, '--'), ('patchy', ORANGE, '--'), ('abacus', BLUE, '-')):
            if '%s|large|%s|profile' % (n, v) in C.files:
                X = C['%s|large|%s|profile' % (n, v)]
                u, sd = X.mean(0), X.std(0, ddof=1)
                c0.fill_between(
                    far, 100 * (d - u - sd), 100 * (d - u + sd), color=c, alpha=0.17, lw=0, zorder=1
                )
                c0.plot(far, 100 * (d - u), l, c=c, lw=1, zorder=3)
        b.set_ylim(0, 1.5)
        c0.set_ylim(-4.6, 4.6)
        [x.set_xlim(0, 90) for x in (b, c0)]
        [x.set_xticks((0, 30, 60)) for x in (b, c0)]
        b.set_xticklabels([])
        [x.set_yticklabels([]) for x in ax[:, j] if j]
    ax[0, 0].set_ylabel(r'$dn/d\ln R$  ($h^3\,$Gpc$^{-3}$)')
    ax[1, 0].set_ylabel('Galaxies / mean')
    ax[2, 0].set_ylabel('Real − simulated (%)')
    [a.yaxis.set_label_coords(-0.3, 0.5) for a in ax[:, 0]]
    fig.text(0.532, 0.651, 'Size of the void $R$ (' + MPC + ')', ha='center', va='center')
    fig.text(0.532, 0.022, 'Distance from the center of the void (' + MPC + ')', ha='center', va='center')
    a, b, c0 = ax[:, 5]
    [
        a.plot([], [], y + l, c=c, ms=2.8, lw=1, label=t)
        for c, t, y, l in ((AQUA, 'small', '^', '--'), (BLUE, 'large', 'o', '-'), (ORANGE, 'VIDE', 's', ':'))
    ]
    a.legend(loc='upper right', bbox_to_anchor=(1.03, 0.9), handlelength=2, labelspacing=0.25, fontsize=6.5)
    [
        b.plot([], [], y + l, c=c, ms=2.8, lw=1, label=t)
        for c, t, y, l in zip(STEPS, ('smallest', 'middle', 'largest'), '^os', (':', '--', '-'))
    ]
    b.legend(loc='lower right', handlelength=2, labelspacing=0.25, fontsize=6.5)
    c0.plot([], [], c=BLUE, lw=1, label='AbacusSummit')
    c0.plot([], [], '--', c=ORANGE, lw=1, label='fast mocks')
    c0.legend(loc='lower right', handlelength=2, labelspacing=0.25, fontsize=6.5, borderaxespad=0.2)
    save(fig, out, 'sizes')


def patch(P, out, half=230.0, thick=20.0, at=None):
    """left: the same part of space as BOSS and DESI's red galaxies see it, without the galaxies that both have. Right: how often the other survey finds a void again, and how many galaxies it has there, against the probability of the void"""
    from scipy.spatial import cKDTree
    from matplotlib.collections import EllipseCollection

    G = np.load(P.stats + '/slab.npz')
    Q = np.load(P.pairs + '/middle_NGC.npz')
    B, D = (
        np.concatenate([G[n + '_NGC'] for n in names]) for names in (('BOSS1', 'BOSS2'), ('LRG1', 'LRG2'))
    )
    pol = lambda q: np.c_[np.arctan2(q[:, 1], q[:, 0]) * 1e5, np.hypot(q[:, 0], q[:, 1]) / 4]
    d, _ = cKDTree(pol(B)).query(pol(D))
    D = D[d > 1.2]  # within 2 arcseconds and a few Mpc/h along the line of sight
    V = {}
    for k, x in (('DESI', 'x0'), ('BOSS', 'x1')):
        V[k] = (Q[x], Q['r_half' + x[1]], Q['clear' + x[1]].astype(bool))
    if at is None:  # the window with the most voids that both see
        best = -1
        x, r, ok = V['BOSS']
        near = cKDTree(V['DESI'][0]).query(x)[0] < 15
        k = np.flatnonzero(ok & (np.abs(x[:, 2]) < thick))
        for c in x[k, :2]:
            q = (np.abs(x[k, :2] - c) < half * 0.8).all(1)
            n = near[k][q].sum() + 0.1 * q.sum()
            best, at = (n, c) if n > best else (best, at)
    fig = plt.figure(figsize=(WIDE, 2.1))
    one = fig.add_gridspec(1, 2, left=0.055, right=0.52, bottom=0.17, top=0.92, wspace=0.05)
    two = fig.add_gridspec(1, 2, left=0.595, right=0.995, bottom=0.17, top=0.92, wspace=0.42)
    ax = [fig.add_subplot(one[0])]
    ax.append(fig.add_subplot(one[1], sharex=ax[0], sharey=ax[0]))
    ax[1].tick_params(labelleft=False)
    for a, k, g, c, other in ((ax[0], 'BOSS', B, ORANGE, 'DESI'), (ax[1], 'DESI', D, BLUE, 'BOSS')):
        x, r, ok = V[k]
        j = np.flatnonzero(ok & (np.abs(x[:, 2]) < thick) & (np.abs(x[:, :2] - at) < half + 40).all(1))
        f = cKDTree(V[other][0]).query(x[j])[0] < 15
        q = (np.abs(g - at) < half + 5).all(1)
        a.scatter(*(g[q] - at).T, s=1.1, c='#6f6d67', lw=0, zorder=1, rasterized=True)
        for m, face in ((~f, 'none'), (f, c)):
            a.add_collection(
                EllipseCollection(
                    2 * r[j][m],
                    2 * r[j][m],
                    0 * r[j][m],
                    units='x',
                    offsets=x[j][m, :2] - at,
                    offset_transform=a.transData,
                    facecolor=face,
                    edgecolor=c,
                    alpha=0.5 if face != 'none' else 1,
                    lw=0.8,
                    zorder=3,
                )
            )
        a.set_xlim(-half, half)
        a.set_ylim(-half, half)
        a.set_aspect('equal')
        a.set_title(k, loc='left')
        a.set_xticks((-200, 0, 200))
        a.set_yticks((-200, 0, 200))
        print(
            k,
            len(j),
            'voids,',
            f.sum(),
            'seen by both;',
            q.sum(),
            'galaxies; z = %.2f' % surveys.redshift(np.hypot(*at)),
        )
    ax[0].set_ylabel(MPC, labelpad=0)
    fig.text(0.29, 0.02, MPC, ha='center')
    C = np.load(P.stats + '/pairs_chance.npz')
    u = (C['edges'][1:] + C['edges'][:-1]) / 2
    a, b = (fig.add_subplot(q) for q in two)
    for k, t, c, y, l in (
        ('middle', 'BOSS, red', INK, 'o', '-'),
        ('far', 'red, emission-line', AQUA, 's', '--'),
    ):
        r, m = C[k + '_real'].sum(0)[: len(u)], C[k + '_mocks'].sum(1)[:, : len(u)]
        again, there = (lambda q, i, j: q[..., i] / q[..., j]), None
        for x, i, j in ((a, 1, 0), (b, 2, 3)):
            s = again(m, i, j)
            x.plot(u, m[..., i].sum(0) / m[..., j].sum(0), l, c=c, lw=1, zorder=2)
            x.errorbar(
                u,
                again(r, i, j),
                s.std(0, ddof=1),
                fmt=y,
                c=c,
                ms=4,
                mec='white',
                mew=0.4,
                elinewidth=0.8,
                zorder=3,
                label=t,
            )
            print(
                k,
                'found again' if i == 1 else 'galaxies there',
                np.round(again(r, i, j), 3),
                'mocks',
                np.round(m[..., i].sum(0) / m[..., j].sum(0), 3),
                'scatter',
                np.round(s.std(0, ddof=1), 3),
            )
        a.plot(u, m[..., 4].sum(0) / m[..., 0].sum(0), ':', c=c, lw=0.9, zorder=1)
    for x, t in ((a, 'Share found by both'), (b, 'Galaxies of the other survey')):
        x.set_xlim(0, 1)
        x.set_xticks((0, 0.5, 1), ('0', '0.5', '1'))
        x.set_xlabel(r'$p_{\rm empty}$', labelpad=1)
        x.set_ylabel(t)
    a.set_ylim(0, 0.56)
    b.set_ylim(0, 1.1)
    b.axhline(1, c=PALE, lw=0.8, zorder=0)
    b.text(0.97, 1.02, 'mean', ha='right', va='bottom', color=GREY, fontsize=6.5)
    a.text(0.97, 0.025, 'by chance', ha='right', va='bottom', color=GREY, fontsize=6.5)
    a.legend(loc='upper left', borderaxespad=0.2, labelspacing=0.25)
    save(fig, out, 'patch')


def stretch_(P, out):
    G, T0 = np.load(P.cosmo + '/growth_real.npz'), np.load(P.lists + '/real/stacks.npz')
    k = 'LRG2|finer|'
    o = slice(48, 64)
    r = np.arange(16) * 6 + 3
    T = G[k + 'answers'][:, o]
    t = 0.05 * stretch.textbook(T0, 'LRG2', 'small', step=2, far=16)
    e, v = 0.05 * T[1], 0.2 * T[0]
    fig, (a, b) = plt.subplots(2, 1, figsize=(SLIM, 3.9), sharex=True, gridspec_kw=dict(hspace=0.05))
    a.axhline(0, c=LINE, lw=0.6, zorder=0)
    a.plot(r, G[k + 'mean'][o], c=PALE, lw=1.3, zorder=1, label='simulated surveys')
    a.errorbar(
        r,
        G[k + 'x'][o],
        G[k + 'std'][o],
        fmt='o',
        c=BLUE,
        ms=3.6,
        mec='white',
        mew=0.4,
        elinewidth=0.8,
        zorder=2,
        label='DESI, small voids of LRG2',
    )
    a.legend(loc='upper right')
    a.set_ylabel('Quadrupole')
    b.axhline(0, c=LINE, lw=0.6, zorder=0)
    b.fill_between(r, t, e, where=e >= t, interpolate=True, color=AQUA, alpha=0.13, lw=0, zorder=1)
    b.plot(r, v, '-.', c=ORANGE, lw=1.3, zorder=3, label='galaxies 20% faster')
    b.plot(r, e, c=AQUA, lw=1.5, zorder=3, label='map stretched by 5%')
    b.plot(r, t, '--', c=AQUA, lw=1.2, zorder=2, label='the same, if voids moved with the galaxies')
    b.set_ylim(-0.1, 0.027)
    b.legend(loc='lower right', labelspacing=0.25, borderaxespad=0.3)
    b.set_ylabel('Change of the quadrupole')
    b.set_xlim(0, 90)
    b.set_xlabel('Distance from the center of the void (' + MPC + ')')
    save(fig, out, 'stretch')


def growth_(P, out):
    R = np.load(P.cosmo + '/cosmology_results.npz')
    T = dict(zip(R['names'], R['table']))
    O = dict(zip(R['names'], R['errors'])) if 'errors' in R.files else {}
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.75), gridspec_kw=dict(wspace=0.2))
    z = np.linspace(0.02, 1.12, 111)
    a.plot(z, cosmology.fs8(z), c=PALE, lw=1.2, zorder=1)
    b.axhline(0, c=PALE, lw=1.2, zorder=1)
    q = dict(fmt='D', c=GREY, ms=2.8, mfc='white', mew=0.7, elinewidth=0.6, zorder=2)
    d = GALAXIES
    s = cosmology.fs8(d[:, 0])
    a.errorbar(d[:, 0] + 0.015, d[:, 1] * s, (d[:, 3] * s, d[:, 2] * s), label='galaxies of DESI DR1', **q)
    b.errorbar(
        d[:, 0] + 0.015, 100 * (1 / d[:, 4] - 1), 100 * np.array([d[:, 5], d[:, 6]]) / d[:, 4] ** 2, **q
    )
    v = VOIDS
    q.update(fmt='v', c='#a37413')
    a.errorbar(v[:, 0] - 0.015, v[:, 1], (v[:, 3], v[:, 2]), label='voids of SDSS, BOSS, eBOSS', **q)
    s = F_AP(v[:, 0])
    b.errorbar(v[:, 0] - 0.015, 100 * (v[:, 4] / s - 1), 100 * v[:, 5] / s, **q)
    for n, t in T.items():
        c, y = look(n)
        w = dict(fmt=y, c=c, ms=4.6, mec='white', mew=0.4, elinewidth=0.7, zorder=3)
        sf, se, cf, ce = O.get(n, (t[6], t[4], t[6], t[4]))
        a.errorbar(
            t[0],
            t[5],
            sf,
            label={'BGS': 'DESI DR1, this work', 'BOSS1': 'BOSS, this work', 'SDSS': 'SDSS, this work'}.get(
                n
            ),
            **w,
        )
        b.errorbar(t[0], 100 * t[3], 100 * se, **w)
        if n in O:
            a.errorbar(t[0], t[5], cf, fmt='none', c=c, elinewidth=1.9, zorder=3)
            b.errorbar(t[0], 100 * t[3], 100 * ce, fmt='none', c=c, elinewidth=1.9, zorder=3)
    a.set_ylim(0.13, 0.87)
    b.set_ylim(-16, 18)
    [x.set_xlim(0.02, 1.08) for x in (a, b)]
    [x.set_xlabel('Redshift') for x in (a, b)]
    a.set_ylabel(r'$f\sigma_8$')
    b.set_ylabel(r'$F_{\rm AP}$ / standard model − 1  (%)')
    h, l = a.get_legend_handles_labels()
    o = sorted(range(len(l)), key=lambda i: ('this' not in l[i], l[i]))
    fig.legend(
        [h[i] for i in o],
        [l[i] for i in o],
        loc='upper center',
        bbox_to_anchor=(0.51, 0.985),
        ncol=5,
        columnspacing=1.6,
    )
    save(fig, out, 'growth')


ROWS = (
    ('SDSS', 'SDSS'),
    ('BGS20', 'BGS20'),
    ('BGS', 'BGS'),
    ('LRG1', 'LRG1'),
    ('LRG2', 'LRG2'),
    ('LRG+ELG', 'LRG+ELG'),
    ('BOSS1', 'BOSS1'),
    ('BOSS2', 'BOSS2'),
    ('DESI', 'all DESI'),
    ('BOSS', 'all BOSS'),
)


def lensing(P, out):
    F, K = np.load(P.cosmo + '/cross_profile_kappa.npz'), np.load(P.cosmo + '/cross_real_kappa.npz')
    fig, ax = plt.subplots(
        1, 3, figsize=(WIDE, 2.55), gridspec_kw=dict(wspace=0.09, width_ratios=(1, 1, 0.95))
    )
    x = F['R'][:21]
    for a, g in zip(ax, ('DESI', 'BOSS')):
        y, w = [], []
        c, f = look(g)
        for m in ('planck', 'act'):
            t = '%s_%s_large_' % (m, g)
            X = F[t + 'mocks']
            y.append((F[t + 'real'][0] - X.mean(0))[:21])
            w.append(X.std(0, ddof=1)[:21] ** -2.0)
        y, w = np.array(y), np.array(w)
        v = (y * w).sum(0) / w.sum(0)
        s = w.sum(0) ** -0.5 * 1.15
        Z = np.mean([F['%s_%s_large_simulated' % (m, g)] for m in ('planck', 'act')], 0)[:, :21]
        e = Z.std(0, ddof=1) / len(Z) ** 0.5
        a.axhline(0, c=LINE, lw=0.6, zorder=0)
        a.fill_between(
            x, 1e3 * (Z.mean(0) - e), 1e3 * (Z.mean(0) + e), color=PALE, alpha=0.35, lw=0, zorder=1
        )
        a.plot(x, 1e3 * Z.mean(0), c=PALE, lw=1.2, zorder=2, label='simulated')
        a.errorbar(
            x,
            1e3 * v,
            1e3 * s,
            fmt=f,
            c=c,
            ms=3.2,
            mec='white',
            mew=0.3,
            elinewidth=0.8,
            zorder=3,
            label='Planck and ACT',
        )
        a.set_ylim(-2.75, 1.05)
        a.set_xlim(-3, 123)
        a.set_title('Large voids of ' + g, loc='left')
        a.legend(loc='lower right')
        a.set_xlabel('Distance on the sky (' + MPC + ')')
    ax[1].set_yticklabels([])
    ax[0].set_ylabel(r'$1000\,\kappa$')
    a = ax[2]
    a.axvline(1, c=PALE, lw=1.2, zorder=0)
    a.yaxis.set_visible(False)
    a.xaxis.set_ticks_position('bottom')
    [a.spines[q].set_visible(False) for q in ('left', 'right', 'top')]
    a.set_title('Large and small voids together', loc='left')
    for i, (n, t) in enumerate(ROWS):
        v, s = K[n][:2]
        k = i + (i > 5) * 0.4 + (i > 7) * 0.4
        both = i > 7
        c, y = look(n)
        lo, hi = max(v - s, -1.5), min(v + s, 3.4)
        a.plot((lo, hi), (-k, -k), c=c, lw=1.4 if both else 0.8, zorder=3)
        a.plot(
            *((v, -k) if -1.5 < v < 3.4 else (np.nan, 0)),
            y,
            c=c,
            ms=4.6 if both else 3.4,
            mec='white',
            mew=0.4,
            zorder=4,
        )
        [
            a.plot(q, -k, h, c=c, ms=2.6, mew=0, zorder=3)
            for q, h in ((lo, '<'), (hi, '>'))
            if q in (-1.5, 3.4)
        ]
        a.text(-3.75, -k, t, va='center', color=INK if both else GREY, fontsize=7)
        a.text(
            7.1,
            -k,
            ('%.2f ± %.2f' % (v, s)).replace('-', '−'),
            va='center',
            ha='right',
            color=INK if both else GREY,
            fontsize=7,
        )
    a.set_xlim(-3.8, 7.1)
    a.set_ylim(-10.5, 0.7)
    a.set_xticks((-1, 0, 1, 2, 3), ('−1', '0', '1', '2', '3'))
    a.set_xlabel('Amplitude ' + r'$A$', x=0.45)
    save(fig, out, 'lensing')


def gravity(P, out):
    R, I, S = (
        np.load(P.cosmo + '/' + f)
        for f in ('cosmology_results.npz', 'cross_real_isw.npz', 'cross_supervoids_together.npz')
    )
    T = dict(zip(R['names'], R['table']))
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(WIDE, 2.6), gridspec_kw=dict(wspace=0.1, width_ratios=(1, 1.02))
    )
    a.axhline(1, c=PALE, lw=1.2, zorder=1)
    for n in T:
        q = R['G_' + n]
        c, y = look(n)
        if q[1] <= -1 or q[2] >= 4:
            continue  # no limit within the range that cosmology.py searches (SDSS)
        a.errorbar(
            T[n][0],
            q[0],
            ([q[0] - q[1]], [q[2] - q[0]]),
            fmt=y,
            c=c,
            ms=4.6,
            mec='white',
            mew=0.4,
            elinewidth=0.9,
            zorder=3,
            label={'BGS': 'DESI DR1', 'BOSS1': 'BOSS', 'SDSS': 'SDSS'}.get(n),
        )
    a.set_xlim(0.02, 1.08)
    a.set_ylim(-0.1, 4.3)
    a.set_xlabel('Redshift')
    a.set_ylabel(r'Lensing over motions, $G$')
    a.legend(loc='upper right', ncol=3)
    rows = [
        ('All voids', None),
        ('DESI', I['DESI'][:2], 'DESI'),
        ('BOSS', I['BOSS'][:2], 'BOSS'),
        ('Supervoids', None),
        ('DESI', S['DESI_all, by depth'][2:4], 'DESI', S['DESI_all, by depth_each'][0]),
        ('BOSS', S['BOSS_all, by depth'][2:4], 'BOSS', S['BOSS_all, by depth_each'][0]),
        ('Kovács et al. 2019', (5.2, 1.6), ''),
    ]
    k = 0
    b.axvline(1, c=PALE, lw=1.2, zorder=0)
    b.axvline(0, c=LINE, lw=0.6, zorder=0)
    b.yaxis.set_visible(False)
    b.xaxis.set_ticks_position('bottom')
    [b.spines[q].set_visible(False) for q in ('left', 'right', 'top')]
    for r in rows:
        if r[1] is None:
            k += 0.35 * (k > 0)
            b.text(-13.3, -k, r[0], va='center', color=INK, fontweight='bold')
        else:
            c, y = look(r[2]) if r[2] else (GREY, 'D')
            b.text(-13.3, -k, r[0], va='center', color=GREY)
            b.errorbar(
                r[1][0],
                -k,
                xerr=r[1][1],
                fmt=y,
                c=c,
                mfc=c if r[2] else 'white',
                ms=4.6 if r[2] else 3.4,
                mec='white' if r[2] else c,
                mew=0.4 if r[2] else 0.8,
                elinewidth=0.9,
                zorder=3,
            )
            b.plot(
                r[3] if len(r) > 3 else [],
                [-k - 0.3] * (len(r[3]) if len(r) > 3 else 0),
                '|',
                c=c,
                ms=3.6,
                mew=0.8,
            )
            b.text(
                11.4, -k, ('%.1f ± %.1f' % tuple(r[1])).replace('-', '−'), va='center', ha='right', color=GREY
            )
        k += 1
    b.set_ylim(-k + 0.4, 0.6)
    b.set_xlim(-13.5, 11.5)
    b.set_xticks((-2, 0, 2, 4, 6), ('−2', '0', '2', '4', '6'))
    b.set_xlabel('Cooling, standard model = 1', x=0.57)
    save(fig, out, 'gravity')


ALL = dict(
    slice=slice_,
    chance=chance,
    sizes=sizes,
    patch=patch,
    stretch=stretch_,
    growth=growth_,
    lensing=lensing,
    gravity=gravity,
)
if __name__ == '__main__':
    from types import SimpleNamespace

    P = SimpleNamespace(
        cosmo=sys.argv[1],
        stats=sys.argv[2],
        lists=sys.argv[3],
        printed=sys.argv[4],
        pairs=os.environ.get('PAIRS', 'data/pairs-v1'),
    )
    out = sys.argv[5]
    os.makedirs(out, exist_ok=True)
    for n in (sys.argv[6].split(',') if len(sys.argv) > 6 else ALL):
        ALL[n](P, out)
