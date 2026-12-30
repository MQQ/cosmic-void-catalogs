"""Draws docs/figures/survey-edges.png: where BOSS and DESI DR1 have mapped everything within 30 Mpc/h of a void, and where an edge is too close"""

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import healpy as hp
from where import *
import mocks

INK, INK2, GRID = '#191919', '#666666', '#e2e2e2'
NEAR, CLEAR = '#84b9f3', '#1757ac'
NS = mocks.NS
C = np.array(hp.pix2vec(NS, np.arange(hp.nside2npix(NS)))).T
RA0 = 120.0
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 11})


def forward(ra, de):
    """Mollweide, an equal-area view of the sky, with right ascension growing to the left"""
    l, b = np.radians((RA0 - np.asarray(ra, float) + 180) % 360 - 180), np.radians(np.asarray(de, float))
    t = b.copy()
    for _ in range(50):
        t = t - (2 * t + np.sin(2 * t) - np.pi * np.sin(b)) / np.maximum(2 + 2 * np.cos(2 * t), 1e-6)
    return 2 * np.sqrt(2) / np.pi * l * np.cos(t), np.sqrt(2) * np.sin(t)


def image(m, y0, y1, n=1500):
    x, y = np.meshgrid(
        np.linspace(-2 * np.sqrt(2), 2 * np.sqrt(2), 2 * n),
        np.linspace(y0, y1, int(n * (y1 - y0) / (2 * np.sqrt(2)))),
        indexing='xy',
    )
    t = np.arcsin(np.clip(y / np.sqrt(2), -1, 1))
    b = np.arcsin(np.clip((2 * t + np.sin(2 * t)) / np.pi, -1, 1))
    l = np.pi * x / (2 * np.sqrt(2) * np.maximum(np.cos(t), 1e-9))
    v = m[hp.ang2pix(NS, (RA0 - np.degrees(l)) % 360, np.degrees(b), lonlat=True)].astype(float)
    v[(abs(l) > np.pi) | (v == 0)] = np.nan
    return v


y0, y1 = float(forward(120, -27)[1]), float(forward(120, 83)[1])
W, H = 11.0, 2.95
w = 0.488 * W
h = w * (y1 - y0 + 0.04) / 5.68
fig = plt.figure(figsize=(W, H))
ax = [fig.add_axes([l, 0.62 / H, w / W, h / H]) for l in (0.008, 0.504)]
for a, title, sub, m, z in (
    (
        ax[0],
        'BOSS',
        '%s of the large voids at z = 0.5 to 0.75 are clear of an edge',
        mocks.M['north'] | mocks.M['south'],
        0.6,
    ),
    (
        ax[1],
        'DESI DR1, dark time',
        '%s of the large voids at z = 0.6 to 0.8 are clear of an edge',
        mocks.M['dark'] > 0,
        0.7,
    ),
):
    s = [
        l for l in open(HERE + '/output/samples.txt') if l.startswith('BOSS2' if title == 'BOSS' else 'LRG2')
    ][0]
    share = '%.0f%%' % (100 * float(s.split('clear')[2].split('(')[1].split(')')[0]))
    i = np.where(m)[0]
    ok = np.zeros(len(m))
    ok[i] = 1 + (mocks.cover(C[i] * float(mocks.dist(z)), 30.0, m, 0.0, 1e9) > 0.95)
    print(
        title, share, 'of the voids; share of the area clear of an edge on the sky %.2f' % (ok[i] == 2).mean()
    )
    for de in range(-20, 80, 20):
        a.plot(
            *forward(np.linspace(RA0 - 179.99, RA0 + 179.99, 300), np.full(300, de)),
            color=GRID,
            lw=0.8,
            zorder=1,
        )
    for ra in range(0, 360, 60):
        x, y = forward(np.full(100, ra + (0 if ra != 300 else 0.01)), np.linspace(-27, 83, 100))
        a.plot(x, y, color=GRID, lw=0.8, zorder=1)
    a.imshow(
        image(ok, y0, y1),
        origin='lower',
        extent=[-2 * np.sqrt(2), 2 * np.sqrt(2), y0, y1],
        cmap=ListedColormap([NEAR, CLEAR]),
        vmin=0.5,
        vmax=2.5,
        interpolation='nearest',
        zorder=2,
    )
    for ra in (240, 180, 120, 60, 0):
        a.text(
            float(forward(ra, -27)[0]),
            y0 - 0.04,
            ('RA %d°' if ra == 240 else '%d°') % ra,
            ha='center',
            va='top',
            color=INK2,
            fontsize=9,
        )
    a.set(xlim=(-2.84, 2.84), ylim=(y0 - 0.02, y1 + 0.02), aspect='equal')
    a.axis('off')
    a.text(0, 1.13, title, transform=a.transAxes, fontsize=13, fontweight='bold', color=INK)
    a.text(0, 1.03, sub % share, transform=a.transAxes, color=INK2)
fig.legend(
    handles=[
        Patch(color=CLEAR, label='Clear of an edge'),
        Patch(color=NEAR, label='In the survey, but too close to an edge'),
    ],
    loc='lower center',
    ncol=2,
    frameon=False,
    labelcolor=INK,
    bbox_to_anchor=(0.5, -0.01),
    handlelength=1.2,
    handleheight=1.0,
)
fig.savefig(os.path.join(ROOT, 'docs', 'figures', 'survey-edges.png'), dpi=160, facecolor='white')
