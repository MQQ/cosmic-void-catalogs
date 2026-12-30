"""Why the answers to a stretch were wrong at first, and where the two failed checks of the AP test come from. Needs the lists that ap_checks.py made, on the machine with the data disk.

    python ap_why.py density /data     moved galaxies against stretched maps: what each does to the density of a sample, and how much of the difference between their answers that explains
    python ap_why.py maps /data        how each real sample changes from our map to the two others, against every simulated survey
    python ap_why.py sides /data       the stretch across the sky, on each side of the Milky Way

These were separate scripts on 28 December 2026. They were put into this file afterwards. In this form only sides was run again, and gave the same numbers. What they printed is in output/ap_why.txt. RULER=c000 in the environment brings the
simulated surveys of that day back."""

import sys
import glob
import io
import re
import contextlib
import numpy as np
import growth
import ap_checks as checks
from astropy.table import Table


def spacing(d, n):
    return np.mean(
        [float(Table.read(f)['sigma'][0]) for f in sorted(glob.glob(d + '/%s_NGC_large.fits' % n))]
    )


def density(folder):
    for n in ('BOSS2', 'BOSS1', 'LRG+ELG', 'LRG2', 'BGS20'):
        b = growth.base(n)
        A = growth.Sample(n, folder, 16, 'moved')
        B = growth.Sample(n, folder, 16, 'maps', A)
        a, m = growth.Reader(A, {}), growth.Reader(B, {})
        few = np.mean(
            [growth.vector(growth.grab((b, i, n, folder + '/map-few')), m.q) - m.X[''][i] for i in m.ids], 0
        )  # what a tenth fewer galaxies do
        s = [
            np.mean([spacing(folder + d % i, n) for i in range(25)])
            for d in (
                '/mocks/' + b + '/%04d',
                '/mocks/' + b + '-tall/%04d',
                '/mocks/' + b + '-flat/%04d',
                '/map-tall/mocks/' + b + '/%04d',
                '/map-flat/mocks/' + b + '/%04d',
                '/map-few/mocks/' + b + '/%04d',
            )
        ]
        print(
            '=== %s: density of the galaxies: moved, stretched by +5%% and -5%%: %+.1f%% and %+.1f%%; the map stretched: %+.1f%% and %+.1f%%; a tenth left out: %+.1f%%'
            % (n, *(100 * ((x / s[0]) ** -3 - 1) for x in s[1:]))
        )
        for j, step, what in (
            (1, 0.05, 'difference of the two answers to a stretch of 5%, over the scatter'),
            (3, 0.03, 'the same for 3% in all directions'),
        ):
            d = (a.T[j] - m.T[j]) * step
            amount = (d @ m.I @ few) / (few @ m.I @ few)
            left = d - amount * few
            print(
                '    %s: chi2 %.1f, of which a change of density by %+.1f%% explains all but %.1f'
                % (what, d @ m.I @ d, -10 * amount, left @ m.I @ left)
            )


def maps(folder):
    show = lambda p, f: ' '.join(f % v for v in np.sort(p)[[0, 1, 2, len(p) // 2, -3, -2, -1]])
    for n in growth.SAMPLES:
        r = growth.Reader(growth.Sample(n, folder), {})
        w = growth.ruler(n)
        old = r.X['']
        ids = list(old)
        read = (r.A @ r.T @ r.I).T
        x0 = growth.vector(growth.grab(('real', 0, n, folder)), r.q)
        for om in checks.MAPS:
            there = folder + '/om' + om
            D = np.array([growth.vector(growth.grab((w, i, n, there)), r.q) - old[i] for i in ids])
            d = growth.vector(growth.grab(('real', 0, n, there)), r.q) - x0
            p, q = D @ read, d @ read
            others = [[not growth.kin(w, i, j) for j in ids] for i in ids]
            far = lambda x, M: (x - M.mean(0)) @ growth.inverse(M, 0.5) @ (x - M.mean(0))
            each = np.array([far(D[k], D[o]) for k, o in enumerate(others)])
            real = np.mean(
                [far(d, D[o]) for o in others]
            )  # each simulated survey, and the real one, against the simulated ones that see other voids
            print(
                '%-8s map %s | stretch: real %+.4f, simulated %s | motions: real %+.3f, simulated %s | all 34 numbers, how far off: real %.0f, simulated %.0f ± %.0f, %d of %d as large'
                % (
                    n,
                    om,
                    q[1],
                    show(p[:, 1], '%+.3f'),
                    q[0],
                    show(p[:, 0], '%+.2f'),
                    real,
                    np.median(each),
                    each.std(ddof=1),
                    (each >= real).sum(),
                    len(each),
                ),
                flush=True,
            )


def sides(folder):
    checks.SAMPLES = tuple(n for n in growth.SAMPLES if n != 'SDSS')
    for cap in ('NGC', 'SGC'):
        checks.CAPS = growth.CAPS = (cap,)
        out = io.StringIO()
        vector = growth.vector
        with contextlib.redirect_stdout(out):
            checks.null(folder, True)
        growth.vector = vector  # null has put its own in its place
        for l in out.getvalue().split('\n'):
            m = re.match(
                r'(\S+)\s+(north against east|one diagonal against the other)\s+(± [0-9.]+) the real survey ([-+0-9.]+)',
                l,
            )
            if m:
                print(cap, m.group(1), m.group(2), m.group(4), m.group(3))
            elif l.startswith('all'):
                print(cap, l)


if __name__ == '__main__':
    {'density': density, 'maps': maps, 'sides': sides}[sys.argv[1]](sys.argv[2])
