"""The sky of DESI DR1 from its public tile list, and simple outlines of BOSS without its small holes. HEALPix maps, nside 256, equatorial.
Writes maps.npz: how often each place was covered in dark and in bright time, and the BOSS outlines."""

import csv
import numpy as np
import healpy as hp
from where import *

NS = 256
NP = hp.nside2npix(NS)
A = hp.nside2pixarea(NS, degrees=True)
RA, DE = hp.pix2ang(NS, np.arange(NP), lonlat=True)
NGC = hp.Rotator(coord=['C', 'G'], deg=True)(RA, DE, lonlat=True)[1] > 0


def passes(program):
    n = np.zeros(NP, int)
    for r in csv.DictReader(open(DESI + 'tiles.csv')):
        if r['SURVEY'] == 'main' and r['PROGRAM'] == program:
            n[
                hp.query_disc(
                    NS, hp.ang2vec(float(r['TILERA']), float(r['TILEDEC']), lonlat=True), np.radians(1.6)
                )
            ] += 1
    return n


def sdss():
    """SDSS survey coordinates lambda and eta"""
    a, d = np.radians(RA - 95.0), np.radians(DE)
    x, y, z = np.cos(a) * np.cos(d), np.sin(a) * np.cos(d), np.sin(d)
    eta = np.degrees(np.arctan2(z, y)) - 32.5
    return -np.degrees(np.arcsin(x)), np.where(eta < -180, eta + 360, eta)


if __name__ == '__main__':
    dark, bright = passes('dark'), passes('bright')
    lam, eta = sdss()
    north = NGC & (eta > -36.25) & (eta < 38.75) & (abs(lam) < 58) & (DE > -3.5)
    south = ~NGC & (
        ((RA > 317) & (DE > -2) & (DE < 14))
        | ((RA < 40) & (DE > -8) & (DE < 32))
        | ((RA > 328) & (DE > -8) & (DE < 32))
    )
    np.savez_compressed(
        WORK + 'maps.npz',
        dark=dark.astype('i1'),
        bright=bright.astype('i1'),
        north=north,
        south=south,
        NGC=NGC,
    )
    area = lambda m: A * m.sum()
    print(
        'BOSS outline: north %.0f, south %.0f deg^2 (the real survey has 7,429 and 2,823 with its holes, arXiv:1509.06529)'
        % (area(north), area(south))
    )
    for n, m in (('dark', dark), ('bright', bright)):
        print(
            'DR1 %-6s time: %.0f deg^2, north %.0f, south %.0f | seen at least twice %.0f, three times %.0f | inside the BOSS outline %.0f'
            % (
                n,
                area(m > 0),
                area((m > 0) & NGC),
                area((m > 0) & ~NGC),
                area(m > 1),
                area(m > 2),
                area((m > 0) & (north | south)),
            )
        )
