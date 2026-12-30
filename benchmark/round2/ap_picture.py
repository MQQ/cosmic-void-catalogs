"""Stacked voids in the right map, in a map stretched by 20 per cent, and in the stretched map searched again. True places of the galaxies, so the stretch is the only distortion.
ap_picture.py U101 2 stacks one universe along one line of sight; ap_picture.py draws docs/figures/ap-circle.png.
"""

import os
import sys
import glob
import numpy as np
import numba as nb
import lib
from paths import *

OUT = os.path.join(WORK, 'picture') + '/'
EPS, H, N = 0.2, 80.0, 40  # stretch, half width in Mpc/h, bins per axis
MAPS = (
    ('right', 'The right map', 'The stacked void is round'),
    ('moved', 'A map stretched by 20%', 'The same voids, moved with the galaxies'),
    ('again', 'The same stretched map', 'Voids found again in it'),
)


@nb.njit(cache=True, fastmath=True)
def pairs(c, x, start, Ls, ng):
    o = np.zeros((N, N))
    K = np.array([int(np.ceil(H / (Ls[a] / ng[a]))) for a in range(3)])
    for i in range(len(c)):
        g = [int(c[i, a] / Ls[a] * ng[a]) for a in range(3)]
        for a in range(-K[0], K[0] + 1):
            for b in range(-K[1], K[1] + 1):
                for d in range(-K[2], K[2] + 1):
                    h = (((g[0] + a) % ng[0]) * ng[1] + (g[1] + b) % ng[1]) * ng[2] + (g[2] + d) % ng[2]
                    for j in range(start[h], start[h + 1]):
                        dx = x[j, 0] - c[i, 0]
                        dy = x[j, 1] - c[i, 1]
                        dz = x[j, 2] - c[i, 2]
                        dx -= Ls[0] * np.round(dx / Ls[0])
                        dy -= Ls[1] * np.round(dy / Ls[1])
                        dz -= Ls[2] * np.round(dz / Ls[2])
                        p = np.sqrt(dx * dx + dy * dy)
                        z = abs(dz)
                        if p < H and z < H:
                            o[int(p / H * N), int(z / H * N)] += 1
    return o


def measure(u, ax):
    fn = f'{OUT}{u}_{ax}.npz'
    if os.path.exists(fn):
        return
    os.makedirs(OUT, exist_ok=True)
    f = f'{UNI}{u}_g1.f32'
    out = {}
    x0, L0 = lib.galaxies(f, ax, 0.0, 0.0)
    x1, L1 = lib.galaxies(f, ax, 0.0, EPS)
    e = np.linspace(0, H, N + 1)
    V = np.pi * np.diff(e**2)[:, None] * 2 * np.diff(e)[None]

    def density(c, x, Ls):
        T = lib.Tracer(x, Ls)
        c = np.mod(c, T.Ls)
        c[c >= T.Ls] = 0
        return pairs(c, T.x, T.start, T.Ls, T.ng) / (len(c) * V * len(x) / T.Ls.prod())

    for k, s in (('own', 1.0), ('own0.6', 0.6)):
        find = lambda x, L: lib.gridws(x, L, sig=s, cell=0.5 * min(s, 1), full=True)[0]['par']
        a, b = find(x0, L0), find(x1, L1)
        out[k + '|right'] = density(a, x0, L0)
        out[k + '|moved'] = density(a * L1 / L0, x1, L1)
        out[k + '|again'] = density(b, x1, L1)
    np.savez_compressed(fn, **out)
    print(u, ax, flush=True)


def draw(k='own'):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.interpolate import RegularGridInterpolator

    plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 11})
    INK, INK2, RING = '#191919', '#666666', '#f47230'
    ramp = LinearSegmentedColormap.from_list(
        'b',
        [
            '#cce3fd',
            '#b6d5f8',
            '#9dc8f7',
            '#84b9f3',
            '#6aabf1',
            '#519ced',
            '#338ced',
            '#257de0',
            '#2370cd',
            '#1b64be',
            '#1757ac',
            '#0f4a96',
            '#0e3d7e',
        ],
    )
    files = sorted(glob.glob(OUT + 'U*_?.npz'))
    D = [np.load(f) for f in files]
    U = [os.path.basename(f)[:4] for f in files]
    US = sorted(set(U))
    e = np.linspace(0, H, N + 1)
    c = 0.5 * (e[1:] + e[:-1])

    def axes(A, lev=0.5):
        """length and width of the ellipse that fits the contour where the density is half the average"""
        f = RegularGridInterpolator((c, c), A, bounds_error=False, fill_value=None)
        r = np.arange(4, 60, 0.25)
        th = np.arange(2.5, 90, 5) * np.pi / 180
        R = []  # angle from the line of sight
        for t in th:
            y = f(np.c_[r * np.cos(t), r * np.sin(t)])
            i = np.where((y[:-1] < lev) & (y[1:] >= lev))[0][0]
            R.append(r[i] + (lev - y[i]) / (y[i + 1] - y[i]) * 0.25)
        w = np.sqrt(np.sin(th))
        return (
            np.linalg.lstsq(
                np.c_[np.cos(th) ** 2, np.sin(th) ** 2] * w[:, None], np.array(R) ** -2.0 * w, rcond=None
            )[0]
            ** -0.5
        )

    mean = lambda m, no=None: np.mean([d[f'{k}|{m}'] for d, u in zip(D, U) if u != no], 0).T
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.9, top=0.862, bottom=0.115, wspace=0.06)
    print(len(D), 'stacks from', len(US), 'universes. Contour at half the average density')
    for a, (m, t, s) in zip(ax, MAPS):
        A = mean(m)
        z, p = axes(A)
        J = np.array([np.divide(*axes(mean(m, u))) for u in US])
        print(
            '%-6s length %.1f width %.1f Mpc/h, ratio %.3f (%.3f)'
            % (m, z, p, z / p, np.sqrt((len(US) - 1) / len(US) * ((J - J.mean()) ** 2).sum()))
        )
        x = np.r_[-c[::-1], c]
        M = np.block([[A[::-1, ::-1], A[::-1]], [A[:, ::-1], A]])
        if m == 'right':
            R0 = 0.5 * (z + p)
        else:
            q = np.linspace(0, 2 * np.pi, 200)
            a.plot(R0 * np.cos(q), R0 * np.sin(q), '--', color=INK, lw=1.2, dashes=(4, 3), zorder=5)
        im = a.imshow(
            M, origin='lower', extent=[-H, H, -H, H], cmap=ramp, vmin=0, vmax=1.1, interpolation='bilinear'
        )
        a.contour(x, x, M, levels=[0.5], colors=[RING], linewidths=2.2)
        a.set(xlim=(-52, 52), ylim=(-52, 52), xticks=[-40, -20, 0, 20, 40], yticks=[-40, -20, 0, 20, 40])
        a.set_xlabel('Across the line of sight (Mpc/h)', color=INK2)
        a.tick_params(colors=INK2, length=0)
        [q.set_visible(False) for q in a.spines.values()]
        a.text(0, 1.115, t, transform=a.transAxes, fontsize=13, fontweight='bold', color=INK)
        a.text(0, 1.045, s, transform=a.transAxes, color=INK2)
        a.text(0, 0, 'length / width\n%.2f' % (z / p), ha='center', va='center', color=INK, linespacing=1.4)
    ax[0].set_ylabel('Along the line of sight (Mpc/h)', color=INK2)
    fig.canvas.draw()
    q = ax[2].get_position()
    cb = fig.colorbar(im, cax=fig.add_axes([0.915, q.y0, 0.012, q.height]), ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, length=0)
    cb.set_label('Galaxies, relative to the average', color=INK2)
    cb.ax.axhline(0.5, color=RING, lw=2.2)
    fig.savefig(os.path.join(ROOT, 'docs', 'figures', 'ap-circle.png'), dpi=160, facecolor='white')


if __name__ == '__main__':
    measure(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else draw()
