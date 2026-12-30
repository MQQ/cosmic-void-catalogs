"""Try voidlayer on a small made-up survey. Takes 10 to 30 seconds.

It makes lognormal mock universes (quick to make, less realistic than an N-body simulation), cuts a survey
with a hole out of each, finds the voids, trains the chance on four universes and checks it on two others.
"""

import csv
import time

import numpy as np
from scipy.ndimage import map_coordinates

from voidlayer import EmptyScore, Survey, reliability

N, CELL, BIAS, DENSITY = (
    128,
    5.0,
    2.0,
    5e-4,
)  # grid cells per side, Mpc/h, galaxy bias, galaxies per (Mpc/h)^3
SIDE = N * CELL


def field(seed):
    """Gaussian field with a BBKS cold-dark-matter spectrum, as deep as sigma_8 = 0.62 (z about 0.5)."""
    k1, kz = np.fft.fftfreq(N, CELL) * 2 * np.pi, np.fft.rfftfreq(N, CELL) * 2 * np.pi
    k = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz**2)
    k[0, 0, 0] = 1
    q = k / 0.19
    t = (
        np.log(1 + 2.34 * q)
        / (2.34 * q)
        * (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4) ** -0.25
    )
    amp = np.sqrt(k**0.96) * t
    amp[0, 0, 0] = 0
    g = np.fft.rfftn(np.random.default_rng(seed).standard_normal((N,) * 3)) * amp
    x = k * 8
    w8 = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    return (
        np.fft.irfftn(g, s=(N,) * 3, axes=(0, 1, 2))
        * 0.62
        / np.fft.irfftn(g * w8, s=(N,) * 3, axes=(0, 1, 2)).std(),
        k,
    )


def inside(p):
    """The survey: a wedge of the box, with a cylinder cut out as if by a bright star."""
    x, y, z = p.T
    wedge = (z > 60) & (z < 580) & (np.abs(x - 320) < 0.45 * z + 40) & (np.abs(y - 320) < 0.45 * z + 40)
    return wedge & ((x - 380) ** 2 + (y - 300) ** 2 > 35**2)


def mock(seed):
    rng = np.random.default_rng(seed + 1000)
    g, k = field(seed)
    matter = np.exp(g - g.var() / 2) - 1
    rate = np.exp(BIAS * g - (BIAS * g).var() / 2) * DENSITY * CELL**3
    count = rng.poisson(rate)
    cells = np.repeat(np.stack(np.nonzero(count), 1), count[count > 0], axis=0)
    gal = (cells + rng.random(cells.shape)) * CELL
    ran = rng.random((int(30 * DENSITY * SIDE**3), 3)) * SIDE
    x = k * 20
    w = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    w[0, 0, 0] = 1
    matter20 = np.fft.irfftn(
        np.fft.rfftn(matter) * w, s=(N,) * 3, axes=(0, 1, 2)
    )  # true matter in 20 Mpc/h spheres
    return gal[inside(gal)], ran[inside(ran)], matter20


def run(seed):
    gal, ran, matter20 = mock(seed)
    t = time.time()
    voids = Survey(gal, ran).find()
    truth = map_coordinates(matter20, (voids['pos'] / CELL - 0.5).T, order=1, mode='wrap')
    voids['truly_empty'] = truth < np.quantile(matter20, 0.10)
    print(
        f'universe {seed}: {len(gal):,} galaxies, {len(truth)} voids, '
        f'{voids["truly_empty"].mean():.0%} truly empty, {time.time() - t:.0f} s'
    )
    return voids


if __name__ == '__main__':
    train, test = [run(s) for s in (1, 2, 3, 4)], [run(s) for s in (5, 6)]
    score = EmptyScore().fit(
        np.concatenate([v['features'] for v in train]), np.concatenate([v['truly_empty'] for v in train])
    )
    for v in test:
        v['chance_empty'] = score(v['features'])
    chance, truth = (np.concatenate([v[key] for v in test]) for key in ('chance_empty', 'truly_empty'))
    print('\nuniverses 5 and 6, which the score has never seen:\nchance given   truly empty   voids')
    for p, share, n in reliability(chance, truth, (0, 0.25, 0.5, 0.75, 1.0001)):
        print(f'{p:12.0%} {share:13.0%} {n:7d}')
    v = test[0]
    with open('demo_voids.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow('x y z delta_min r_core r_half coverage chance_empty'.split())
        for row in zip(
            *v['pos'].T, *(v[key] for key in ('delta_min', 'r_core', 'r_half', 'coverage', 'chance_empty'))
        ):
            w.writerow([f'{q:.3f}' for q in row])
    print('\nvoids of universe 5 written to demo_voids.csv')
