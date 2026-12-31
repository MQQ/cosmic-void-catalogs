"""The machine-readable table of the paper (paper/tab3.txt, after the number of the paper's table of the columns): the large voids of the real surveys that are clear of the edges, in the format of the AAS journals (https://journals.aas.org/mrt-standards/).

    python paper_table.py data/v1.2/real/large.fits paper/tab3.txt

The title comes from voids.tex in the folder of the new file. The paper's table of the columns says in print what each one is. The file is read back with astropy and compared with the list, column by column.
"""

import os
import re
import sys
import textwrap
import numpy as np
from astropy.io import ascii
from astropy.table import Table

# label, column of the list, format, unit, explanation. In this format h would mean an hour, so the h of the Hubble constant stands in the notes
COLUMNS = (
    ('Name', 'name', 'A', '---', 'Name of the void (1)'),
    ('Sample', 'sample', 'A', '---', 'Sample of galaxies (2)'),
    ('RAdeg', 'ra', 'F7.3', 'deg', 'Right ascension of the center (J2000)'),
    ('DEdeg', 'dec', 'F7.3', 'deg', 'Declination of the center (J2000)'),
    ('z', 'z', 'F6.4', '---', 'Redshift of the center'),
    (
        'Rhalf',
        'r_half',
        'F4.1',
        'Mpc',
        '? Radius of the sphere that holds half of the expected number of galaxies (3)',
    ),
    (
        'Rcore',
        'r_core',
        'F5.1',
        'Mpc',
        'Radius of a sphere with the volume of the valley below the mean density (3)',
    ),
    ('Rzone', 'r_zone', 'F5.1', 'Mpc', 'Radius of a sphere with the volume of the whole valley (3)'),
    ('Depth', 'depth', 'F6.3', '---', '[-1,0] Smoothed density contrast at the center'),
    ('N20', 'n20', 'I3', '---', 'Number of galaxies within 20 Mpc of the center (3)'),
    ('W20', 'w20', 'F5.1', '---', 'Sum of the weights of these galaxies'),
    ('E20', 'e20', 'F5.1', '---', 'Number of galaxies expected there without structure'),
    (
        'Cover',
        'cover',
        'F5.3',
        '---',
        '[0.9,1] Share of the sphere of two galaxy separations that lies inside the survey',
    ),
    ('pempty', 'p_empty', 'F5.3', '---', '[0,1] Probability that the void is truly empty (4)'),
    ('Primary', 'primary', 'I1', '---', '[0,1] 1 if no better sample covers this place (5)'),
    ('Twin', 'twin', 'I1', '---', '[0,1]? 1 if a second survey sees the void, too (6)'),
)
NOTES = (
    'Sample, side of the Galaxy (N or S), kind (L for large), and number, in the order of Rcore. In the literature the acronym SBDV and a blank go before the name, such as SBDV LRG2-N-L00017.',
    'The samples are described in Table 1 of the article.',
    'Comoving, in units of Mpc/h with h = H_0_/(100 km/s/Mpc), in a flat universe with a matter density of 0.3152. Rhalf is blank for the few voids around which no sphere of 6 to 100 Mpc/h holds as few galaxies. Rcore and Rzone are 0 for the few voids to which the grid assigns no cell.',
    'That the matter within 20 Mpc/h of the center (10 Mpc/h for SDSS and BGS20) is among the emptiest 10% of all places. Learned from simulated surveys.',
    'The voids with a 1 count each place once.',
    '0 if it does not see it. Blank where no second survey looked.',
)


def pick(source):
    t = Table.read(source)
    t = t[np.asarray(t['clear']).astype(bool)]
    out = []
    for label, c, f, unit, say in COLUMNS:
        x = np.asarray(t[c])
        if f == 'A':
            x = np.array([(s.decode() if isinstance(s, bytes) else str(s)).strip() for s in x])
            f = 'A%d' % max(map(len, x))
            s = x
        elif f[0] == 'I':
            none = x < 0
            s = np.array(['' if n else '%d' % round(float(v)) for v, n in zip(x, none)])
        else:
            d = int(f[-1])
            s = np.array(['' if not np.isfinite(v) else '%.*f' % (d, v) for v in x.astype('f8')])
            s = np.array([re.sub(r'^-(0\.?0*)$', r'\1', v) for v in s])  # no -0.000
        wide = int(re.search(r'\d+', f)[0])
        assert max(map(len, s)) <= wide, (label, max(map(len, s)))
        out.append((label, f, unit, say, wide, s))
    return t, out


def write(cols, target):
    title = re.search(
        r'(?m)^\\title\{(.*)\}$', open(os.path.join(os.path.dirname(target), 'voids.tex')).read()
    )[1]
    bar, thin = '=' * 80, '-' * 80
    at = 1
    lines = textwrap.wrap('Title: ' + title, 80, subsequent_indent=' ' * 7) + [
        'Authors: Mao Q.',
        'Table: Columns of the Catalogs',
        bar,
        'Byte-by-byte Description of file: ' + target.split('/')[-1],
        thin,
        '   Bytes Format Units  Label   Explanations',
        thin,
    ]
    for label, f, unit, say, wide, s in cols:
        span = '%4d-%3d' % (at, at + wide - 1) if wide > 1 else '    %4d' % at
        head = '%s  %-5s  %-5s %-8s' % (span, f, unit, label)
        w = textwrap.wrap(say, 80 - len(head))
        lines += [head + w[0]] + [
            ' ' * (len(head) + 1) + v for v in textwrap.wrap(' '.join(w[1:]), 79 - len(head))
        ]
        at += wide + 1
    lines += (
        [thin]
        + [
            v
            for i, n in enumerate(NOTES)
            for v in textwrap.wrap('Note (%d): %s' % (i + 1, n), 80, subsequent_indent=' ' * 4)
        ]
        + [thin]
    )
    rows = [
        ' '.join(
            ('%-*s' if f[0] == 'A' else '%*s') % (w, v) for (_, f, _, _, w, _), v in zip(cols, row)
        ).rstrip()
        for row in zip(*(c[5] for c in cols))
    ]
    text = '\n'.join(lines + rows) + '\n'
    assert text.isascii()
    open(target, 'w').write(text)
    return len(rows)


def check(t, cols, target):
    """what a reader gets out of the file, against the list"""
    r = ascii.read(target, format='mrt')
    assert len(r) == len(t) and r.colnames == [c[0] for c in COLUMNS], r.colnames
    for label, c, f, unit, say in COLUMNS:
        x = np.asarray(t[c])
        y = r[label]
        m = np.ma.getmaskarray(np.ma.asarray(y))
        if f == 'A':
            assert all((a.decode() if isinstance(a, bytes) else a).strip() == b for a, b in zip(x, y)), label
            continue
        none = ~np.isfinite(x.astype('f8')) | ((x < 0) if f[0] == 'I' else False)
        assert (m == none).all(), (label, m.sum(), none.sum())
        off = np.abs(np.asarray(y)[~m].astype('f8') - x[~m].astype('f8')).max()
        assert (
            off
            <= 0.5001 * 10.0 ** -(int(f[-1]) if f[0] == 'F' else 0) + 1e-6 * np.abs(x[~m].astype('f8')).max()
        ), (label, off)
        print(
            '%-8s %-5s blank %5d  range %s to %s'
            % (label, f, m.sum(), np.asarray(y)[~m].min(), np.asarray(y)[~m].max())
        )


if __name__ == '__main__':
    t, cols = pick(sys.argv[1])
    n = write(cols, sys.argv[2])
    check(t, cols, sys.argv[2])
    print('%d voids written and read back' % n)
