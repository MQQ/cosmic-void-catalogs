"""Try the void finder on a small made-up universe. Takes about 20 seconds, and needs no data.

It fills a box with matter (a lognormal field with the clustering of cold dark matter), puts galaxies into it,
cuts out a survey with a hole, finds the large and the small voids, and asks how many of them are truly empty of matter.

    python example.py
"""

import os
import sys

import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "finder"))
from voids import Sample  # noqa: E402

CELLS, SIDE = 160, 800.0  # the box: cells per side, and its length in Mpc/h
BIAS, DENSITY = 2.0, 4e-4  # galaxies like the red ones of BOSS and DESI, per cubic Mpc/h
SIGMA8 = 0.62  # how strongly matter clusters at a redshift of about 0.5


def waves():
    """length of the wave vector on the grid of the Fourier transform"""
    k = 2 * np.pi * np.fft.fftfreq(CELLS, SIDE / CELLS)
    kz = 2 * np.pi * np.fft.rfftfreq(CELLS, SIDE / CELLS)
    size = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz**2)
    size[0, 0, 0] = 1
    return size


def sphere(k, radius):
    """Fourier transform of a sphere"""
    x = k * radius
    return 3 * (np.sin(x) - x * np.cos(x)) / x**3


def smooth(field, window):
    window = window.copy()
    window[0, 0, 0] = 1
    return np.fft.irfftn(np.fft.rfftn(field) * window, s=field.shape, axes=(0, 1, 2))


def universe(rng):
    """a Gaussian field with the spectrum of cold dark matter (Bardeen et al. 1986)"""
    k = waves()
    q = k / 0.19
    transfer = np.log(1 + 2.34 * q) / (2.34 * q)
    transfer *= (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4) ** -0.25
    amplitude = k**0.48 * transfer
    amplitude[0, 0, 0] = 0
    field = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((CELLS,) * 3)) * amplitude, s=(CELLS,) * 3, axes=(0, 1, 2))
    return field * SIGMA8 / smooth(field, sphere(k, 8.0)).std()


def in_survey(p):
    """a wedge, with a hole as if a bright star had been in the way"""
    x, y, z = p.T
    wedge = (z > 80) & (z < 720) & (abs(x - 400) < 0.45 * z + 40) & (abs(y - 400) < 0.45 * z + 40)
    return wedge & ((x - 470) ** 2 + (y - 380) ** 2 > 35**2)


def cover(centres, randoms, radius):
    """share of a sphere around each centre that lies inside the survey, from the random points"""
    from scipy.spatial import cKDTree

    full = len(randoms) / in_survey(np.random.default_rng(0).random((400_000, 3)) * SIDE).mean() / SIDE**3
    count = np.array([len(i) for i in cKDTree(randoms).query_ball_point(centres, radius)])
    return count / (full * 4 / 3 * np.pi * radius**3)


def main():
    rng = np.random.default_rng(5)
    field = universe(rng)
    matter = np.exp(field - field.var() / 2)
    galaxies = np.exp(BIAS * field - BIAS**2 * field.var() / 2)
    number = rng.poisson(galaxies * DENSITY * (SIDE / CELLS) ** 3)
    cell = np.repeat(np.argwhere(number), number[number > 0], axis=0)
    galaxies = (cell + rng.random(cell.shape)) * SIDE / CELLS
    randoms = rng.random((int(25 * DENSITY * SIDE**3), 3)) * SIDE
    galaxies, randoms = galaxies[in_survey(galaxies)], randoms[in_survey(randoms)]
    within20 = smooth(matter, sphere(waves(), 20.0))
    empty = np.quantile(within20, 0.10)  # truly empty: among the emptiest tenth of all places

    sample = Sample(galaxies, randoms)
    print(f"{len(galaxies):,} galaxies, {sample.spacing:.1f} Mpc/h apart on average")
    for name, length in (("large", 1.0), ("small", 0.6)):
        found = sample.find(length)
        clear = cover(found["pos"], randoms, 2 * sample.spacing) > 0.9
        truth = map_coordinates(within20, (found["pos"] / SIDE * CELLS - 0.5).T, order=1, mode="wrap") < empty
        print(f"\n{name} voids: {len(clear)}, {clear.sum()} of them clear of the edges, {truth[clear].mean():.0%} of these truly empty")
        print("     x      y      z   Mpc/h   depth   size of the valley   truly empty")
        for i in np.flatnonzero(clear)[np.argsort(-found["r_core"][clear])][:5]:
            x, y, z = found["pos"][i]
            print(f"{x:6.1f} {y:6.1f} {z:6.1f} {found['depth'][i]:15.2f} {found['r_core'][i]:12.1f} Mpc/h {'yes' if truth[i] else 'no':>13}")


if __name__ == "__main__":
    main()
