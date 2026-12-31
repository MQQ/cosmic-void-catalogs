"""Every number of the paper that comes from our results: paper/numbers.tex and the tables of the voids and of growth and geometry.

    python paper_numbers.py <lists> <statistics> <cosmology> <printed> <out>
        lists: the real surveys' lists, such as data/v1.0/real. statistics: results.npz of statistics.py and chance_voids.npz of chance_voids.py. cosmology: the numbers of cosmology.py, cross.py and supervoids.py, such as data/cosmology-v1.
        printed: the folder with what the programs printed (finder/output). out: paper

What a number means is said by its name in paper/voids.tex. Text that depends on the outcome is in paper/texts.tex, written by hand.
"""

import os
import re
import sys
import numpy as np
from scipy.stats import chi2
from astropy.table import Table
import growth

SAMPLES = ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'LRG1', 'BOSS2', 'LRG2', 'LRG+ELG')
KINDS = ('large', 'small', 'vide')
Z = {
    'SDSS': '0.02--0.106',
    'BGS20': '0.02--0.24',
    'BGS': '0.1--0.4',
    'BOSS1': '0.2--0.5',
    'LRG1': '0.4--0.6',
    'BOSS2': '0.5--0.75',
    'LRG2': '0.6--0.8',
    'LRG+ELG': '0.8--1.1',
}
GALAXIES = {
    'SDSS': (r'SDSS main, $M_r<-20$', '132,834', '5.7', '0.018'),
    'BGS20': (r'DESI bright, $M_r<-20$', '996,226', '6.6', '0.15'),
    'BGS': (r'DESI bright, $M_r<-21.5$', '300,043', '15.6', '0.48'),
    'BOSS1': ('BOSS DR12', '604,001', '15.2', '1.86'),
    'LRG1': ('DESI red', '506,911', '16.0', '1.13'),
    'BOSS2': ('BOSS DR12', '594,003', '18.9', '3.40'),
    'LRG2': ('DESI red', '771,894', '16.1', '2.01'),
    'LRG+ELG': ('DESI red, emission-line', '1,876,187', '15.2', '4.51'),
}  # what they are, their number and spacing, and the volume clear of the edges, from census.py
OUT = {}


def put(name, text):
    assert name.isalpha() and name not in OUT, name
    OUT[name] = text


def whole(n):
    return '%.0f' % n if n < 1e4 else format(int(round(n)), ',')


def per(x):
    return '%.0f\\%%' % (100 * x)


def bare(x):
    return '%.0f' % (100 * x)  # in tables the % stands in the heading


def span(x):
    a, b = per(min(x)), per(max(x))
    return a if a == b else a + ' to ' + b


def math(t):
    return '\\ensuremath{' + t + '}'


def pm(x, s, d=2):
    return '%.*f\\pm%.*f' % (d, x, d, s)


def updown(q, d=2):
    up, down = ('%.*f' % (d, x + 1e-9) for x in (q[2] - q[0], q[0] - q[1]))
    return '%.*f' % (d, q[0]) + ('\\pm' + up if up == down else '^{+%s}_{-%s}' % (up, down))


def read(f):
    return open(PRINTED + '/' + f).read()


def lists(folder, statistics):
    T = {k: Table.read('%s/%s.fits' % (folder, k)) for k in KINDS}
    name = {k: np.array([str(s).strip() for s in t['sample']]) for k, t in T.items()}
    g = lambda k, c: np.asarray(T[k][c])
    clear = {k: g(k, 'clear').astype(bool) for k in KINDS}
    p = {k: g(k, 'p_empty').astype('f8') for k in KINDS}
    for k in KINDS:
        put('n' + k.capitalize(), whole(clear[k].sum()))
        put('n' + k.capitalize() + 'Once', whole((clear[k] & g(k, 'primary').astype(bool)).sum()))
    put('sumLarge', whole(round(p['large'][clear['large']].sum(), -2)))
    put('nSure', whole((clear['large'] & (p['large'] > 0.9)).sum()))
    V = np.load(statistics + '/chance_voids.npz')
    s, q = V['vide|sample'], V['vide|chance'] < 0.1
    w = np.array(
        [(clear['vide'] & (name['vide'] == str(n))).sum() / (s == i).sum() for i, n in enumerate(V['names'])]
    )[
        s
    ]  # VIDE's voids with a low chance: how many the real surveys have, and how many of the simulated ones are truly empty
    put('lowVide', per((p['vide'][clear['vide']] < 0.1).mean()))
    put('lowVideTrue', per(w[q & (V['vide|rank'] < 0.1)].sum() / w[q].sum()))
    rows = []
    for n in SAMPLES:
        k = {q: clear[q] & (name[q] == n) for q in KINDS}
        c = [[whole(k[q].sum()), bare(p[q][k[q]].mean())] for q in KINDS]
        c[0] += ['%.1f' % np.nanmedian(g('large', 'r_half')[k['large']])]
        rows.append(' & '.join([n, GALAXIES[n][0], Z[n], *GALAXIES[n][1:]] + sum(c, [])))
    table(
        'samples',
        r'''\begin{deluxetable*}{llcrccrccrcrc}
\tabletypesize{\scriptsize}
\setlength{\tabcolsep}{1.6pt}
\tablecaption{The Galaxy Samples and Their Voids \label{tab:samples}}
\tablehead{ & & & & & & \multicolumn{3}{c}{Large Voids} & \multicolumn{2}{c}{Small Voids} & \multicolumn{2}{c}{VIDE Voids} \\ \cline{7-9} \cline{10-11} \cline{12-13} \colhead{Sample} & \colhead{Galaxies} & \colhead{Redshift} & \colhead{Number} & \colhead{$\ell$} & \colhead{Volume} & \colhead{Number} & \colhead{Empty} & \colhead{$R_{1/2}$} & \colhead{Number} & \colhead{Empty} & \colhead{Number} & \colhead{Empty} \\ & & & & \colhead{($h^{-1}$\,Mpc)} & \colhead{($h^{-3}$\,Gpc$^3$)} & & \colhead{(\%)} & \colhead{($h^{-1}$\,Mpc)} & & \colhead{(\%)} & & \colhead{(\%)}}
''',
        rows,
        r'''\tablecomments{Left: the galaxies (absolute magnitudes for $h=1$), their mean separation $\ell$, and the volume in which a large void would be clear of the edges. Right: the voids that are clear of the edges (Section~\ref{sec:edges}), the share of truly empty ones, that is, the mean of \Pempty\ (Section~\ref{sec:chance}), and the median of the size $R_{1/2}$ (Section~\ref{sec:ours}).}
\end{deluxetable*}
''',
    )
    share = {n: clear['large'][name['large'] == n].mean() for n in SAMPLES}
    put('clearBOSS', span([share[n] for n in ('SDSS', 'BOSS1', 'BOSS2')]))
    put('clearDESI', span([v for n, v in share.items() if n not in ('SDSS', 'BOSS1', 'BOSS2')]))
    z = g('large', 'z')
    b = clear['large'] & np.char.startswith(name['large'], 'BOSS')
    put('trueNear', per(p['large'][b & (z > 0.5) & (z < 0.6)].mean()))
    put('trueFar', per(p['large'][b & (z > 0.65)].mean()))
    s = {n: T['large']['spacing'][(name['large'] == n)][0] for n in ('BGS', 'BGS20')}
    put('densBGS', '%.0f' % (s['BGS'] / s['BGS20']) ** 3)
    n = {
        k: [0, 0] for k in KINDS
    }  # the comparisons with the simulated surveys: how many, and how many are not rarer than 1%. Not counting how empty the centres are, which the paper takes up by itself
    for l in read('statistics.txt').split('\n'):
        q = re.search(r'probability (\d\S*)', l)
        kind = l.split()[2].strip(':') if l.startswith('===') else kind if l else None
        if q and not re.match(r'  (truly empty|share of truly|density within)', l):
            n[kind][0] += 1
            n[kind][1] += float(q.group(1)) >= 0.01
    for k in KINDS:
        put('nTests' + k.capitalize(), str(n[k][0]))
        put('nAgree' + k.capitalize(), str(n[k][1]))


def printed():
    best = {}
    kind = None
    safest = []
    for l in read('truth_learn.txt').split(
        '\n'
    ):  # how far the chance is off, in simulations that it was not learned from
        if l.startswith('---'):
            kind = l.split()[1]
        elif 'largest miss of a bin' in l and ', clear ' in l[:40]:
            best.setdefault(kind, []).append(float(re.search(r'largest miss of a bin (\S+)', l).group(1)))
            safest += [float(re.search(r'the safest tenth: (\S+)', l).group(1))] if kind == 'large' else []
    put('safestTenth', span(safest))
    for k in KINDS:
        put('miss' + k.capitalize(), '%.0f' % (100 * np.nanmax(best[k])))
    test = [
        float(x)
        for a in ('rule4', 'rule4_flat')
        if os.path.exists(PRINTED + '/testset_%s.txt' % a)
        for x in re.findall(r'RULE 4: .*?the worst tenth (\S+) \(', read('testset_%s.txt' % a))
    ]
    put('pMiss', '%.0f' % (100 * max([np.nanmax(best['large']), np.nanmax(best['small'])] + test)))
    s = {k: [] for k in KINDS}  # and in the test set
    for l in read('truth_show.txt').split('\n'):
        q = re.match(r'(\S+)\s+(large|small|vide)\s*:.*\| clear\s+(\d+), (\S+) ', l)
        if q and int(q.group(3)) > 1000:
            s[q.group(2)].append(float(q.group(4)))
    for k in KINDS:
        put('true' + k.capitalize(), span(s[k]))
    d, m = [], []
    for l in read('compare.txt').split('\n'):
        q = re.match(r'(\S+)\s+large (\w+) .*per galaxy (\S+) \| median size (\S+), (\S+)', l)
        if q and q.group(1) not in ('SDSS', 'BGS20'):
            d.append(float(q.group(3)) - 1)
            m.append(abs(float(q.group(4)) / float(q.group(5)) - 1))
    if d:
        put('numberDiff', span(d))
        put('sizeDiff', per(max(m)))


def cosmology(folder):
    L = lambda f: np.load(folder + '/' + f + '.npz')
    R, K, I, S = (
        L('cosmology_results'),
        L('cross_real_kappa'),
        L('cross_real_isw'),
        L('cross_supervoids_together'),
    )
    names = [str(n) for n in R['names']]
    T = dict(zip(names, R['table']))
    E = (
        dict(zip(names, R['errors']))
        if 'errors' in R.files
        else {n: (T[n][6], T[n][4], T[n][6], T[n][4]) for n in names}
    )
    Q = R['main|parts'] if 'main|parts' in R.files else np.zeros((8, 2))
    m = R['main']
    put('gAll', math(pm(m[0], m[1], 3)))
    put('gAllFull', pm(m[0], m[1], 3))
    put('fAll', math(pm(1 + m[3], m[4], 3)))
    put('fAllFull', pm(1 + m[3], m[4], 3))
    put('omAll', updown(m[6:9]))
    for t in ('DESI', 'BOSS'):
        put('g' + t, math(pm(*R[t][:2], 3)))
        put('f' + t, math(pm(1 + R[t][3], R[t][4], 3)))
    rows = [
        '%s & %.2f & $%s$ & %.3f & $%s$ & %.3f'
        % (
            n,
            T[n][0],
            pm(T[n][5], E[n][0], 2 if n == 'SDSS' else 3),
            T[n][7],
            pm(T[n][8], growth.F_AP(T[n][0]) * E[n][1], 3),
            growth.F_AP(T[n][0]),
        )
        for n in SAMPLES
        if n in names
    ]
    table(
        'growth',
        r'''\begin{deluxetable*}{lccccc}
\tablecaption{Growth and Geometry from the Voids \label{tab:growth}}
\tablehead{ & & \multicolumn{2}{c}{$f\sigma_8$} & \multicolumn{2}{c}{$F_{\rm AP}$} \\ \cline{3-4} \cline{5-6} \colhead{Sample} & \colhead{Mean $z$} & \colhead{Voids} & \colhead{Standard Model} & \colhead{Voids} & \colhead{Standard Model}}
''',
        rows,
        r'''\tablecomments{The errors contain all parts of Section~\ref{sec:parts}. The standard model has the parameters of \citet{planck2020}.}
\end{deluxetable*}
''',
    )
    for t, (a, b) in zip(
        ('Chance', 'Speeds', 'Number', 'Fibers', 'Clustering', 'Recipes', 'Others', 'Test'), Q
    ):
        put(
            'part' + t, '%.3f' % a + (' and %.3f' % b if b else '')
        )  # the eight parts of the errors of the averages
    assert abs((Q**2).sum(0) ** 0.5 / np.array([m[1], m[4]]) - 1).max() < 0.02
    for t, k in (('All', 'all'), ('DESI', 'DESI'), ('BOSS', 'BOSS')):
        put('a' + t, math(pm(*K[k][:2])))
        put('G' + t, math(updown(R['G_' + k])))
    put('aAllFull', pm(*K['all'][:2]))
    put('GAllFull', updown(R['G_all']))
    put('GBelow', math('%.1f\\sigma' % ((1 - R['G_all'][0]) / (R['G_all'][2] - R['G_all'][0]))))
    from cosmology import rate, OM

    x = {n: R['G_' + n] for n in names}
    for t, use in (
        ('DESI', [n for n in names if n[:3] in ('BGS', 'LRG')]),
        ('BOSS', [n for n in names if n.startswith('BOSS')]),
    ):
        z = np.average([T[n][0] for n in use], weights=[(x[n][6] * x[n][8] / x[n][5]) ** 2 for n in use])
        put('EG' + t, math(updown(np.array(R['G_' + t][:3]) * OM / rate(z), 3)))
        put('EGz' + t, '%.2f' % z)
    i = I['all']
    put('iAll', math(pm(*i[:2])))
    put('iLimit', '%.1f' % (i[0] + 3 * i[1]))
    s = S['all_all, by depth']
    put('sAll', math(pm(s[2], s[3], 1)))
    put('sAllFull', math(pm(s[2], s[3], 1)))
    b, e = S['BOSS_all, by depth'], S['BOSS_all, by depth_each']
    put('sBOSS', math(pm(b[2], b[3], 1)))
    put('sBossFirst', math(pm(e[0][2], e[1][2], 1)))
    put('sBossShorter', '$%.1f$' % e[0][1])
    put('sBossLonger', '$%.1f$' % e[0][3])
    put('sBossSpread', '%.1f' % b[4])
    put('sDesiSpread', '%.1f' % S['DESI_all, by depth'][4])
    put('sTension', math('%.1f\\sigma' % ((5.2 - s[2]) / (1.6**2 + s[3] ** 2) ** 0.5)))
    put('aBossBelow', math('%.1f\\sigma' % ((1 - K['BOSS'][0]) / K['BOSS'][1])))
    g = L(
        'cross_parts_show'
    )  # against arXiv:1811.07812. The lensing at the galaxies, with the angular scales weighted as for the voids
    for t, f in (('ACT', 'act'), ('Planck', 'planck')):
        v = [float(x[0]) for x in L('cross_normal_' + f).values()]
        a, b = '%.2f' % min(v), '%.2f' % max(v)
        put('shows' + t, a if a == b else a + ' to ' + b)
    for t, n in (('Near', 'BOSS1'), ('Far', 'BOSS2'), ('One', 'LRG1'), ('Two', 'LRG2'), ('Three', 'LRG+ELG')):
        put('gal' + t, math(pm(*g[n][2:4])))
    g = L('cross_same_sky_show')
    a, v = g['z = 0.4 to 0.75'], g['voids']
    put('sameBoss', math(pm(a[0], a[2])))
    put('sameDesi', math(pm(a[1], a[3])))
    put('sameLess', math(pm(-a[4], a[5], 3)))
    put('sameVoidBoss', math(pm(v[0], v[2])))
    put('sameVoidDesi', math(pm(v[1], v[3])))
    put(
        'sameVoidSigma', math('%.1f\\sigma' % abs(v[4] / v[5]))
    )  # the lensing where BOSS and DESI see the same sky (same_sky.py)
    put('stretchAll', math('%+.3f\\pm%.3f' % (m[3], m[4])))
    put('gChi', '%.1f' % m[2])
    put('fChi', '%.1f' % m[5])
    put('fChance', per(chi2.sf(m[5], len(names) - 1)))
    far = {n: (T[n][8] / growth.F_AP(T[n][0]) - 1) / E[n][1] for n in names}
    put('fHigh', math('%.1f\\sigma' % far['BOSS2']))
    put('fSecond', math('%.1f\\sigma' % far['BGS']))
    put(
        'fLow', math('%.1f\\sigma' % -min(far.values()))
    )  # who is high and who is low: checked by hand in the text
    out = max(
        abs(m[0] - 1) / m[1],
        abs(m[3]) / m[4],
        abs(K['all'][0] - 1) / K['all'][1],
        abs(1 - R['G_all'][0])
        / (R['G_all'][2] - R['G_all'][0] if R['G_all'][0] < 1 else R['G_all'][0] - R['G_all'][1]),
        abs(i[0] - 1) / i[1],
        abs(s[2] - 1) / s[3],
    )
    put('worst', '%.1f' % out)
    print('the largest difference from the standard model: %.2f sigma' % out)
    put(
        'ourPercent',
        '%.0f\\%%, %.0f\\%%, and %.0f\\%%'
        % tuple(100 * E[n][0] / T[n][7] for n in ('LRG1', 'LRG2', 'LRG+ELG')),
    )


def scattering(folder):
    """how much the readings of detailed simulations scatter over those of the fast mocks that set the errors: rms over the samples. Our own surveys (all samples but SDSS), and DESI's detailed mocks (its samples that have fast mocks).
    The error of it comes from drawing the simulations again"""
    G = np.load(folder + '/growth_real.npz')
    rng = np.random.default_rng(1)
    for who, key, names, at_once in (
        ('', 'sims', [n for n in SAMPLES if n != 'SDSS'], 4),
        ('Desi', 'detailed', ['BGS', 'LRG1', 'LRG2', 'LRG+ELG'], 1),
    ):
        if names[0] + '|main|' + key not in G.files:
            continue
        many = len(G[names[0] + '|main|' + key]) // at_once
        for j, t in enumerate(('Growth', 'Stretch')):
            fast = {n: G[n + '|main|scatter'][:, j].std(ddof=1) for n in names}
            one = (
                lambda o: np.mean(
                    [
                        (
                            np.concatenate(
                                [G[n + '|main|' + key][at_once * p : at_once * (p + 1), j] for p in o]
                            ).std(ddof=1)
                            / fast[n]
                        )
                        ** 2
                        for n in names
                    ]
                )
                ** 0.5
            )
            put(
                'scatter' + who + t,
                math(pm(one(range(many)), np.std([one(rng.integers(0, many, many)) for _ in range(2000)]))),
            )


def checks():
    """the tests of growth and geometry, from what the programs printed: growth.py test, ap_checks.py real, cosmology.py choices, and growth.py real for one side of the Galaxy alone"""
    V = {}
    n = None
    span2 = lambda x, d: '%.*f to %.*f' % (d, min(x), d, max(x))
    per1 = lambda x: '$%+.1f\\%%$' % (100 * x)
    for l in read('growth_test.txt').split('\n'):
        if l.startswith('---'):
            n = l.split()[1].rstrip(',') if ', main:' in l else None
        q = re.match(r'  ([-+]\w+)\s+b (\S+) ± \S+, e (\S+) ±.*?\(should be b (\S+), e (\S+), a', l)
        if q and n not in (None, 'SDSS'):
            V.setdefault(q.group(1), []).append([float(x) for x in q.groups()[1:]])
    put('slowBack', span2([v[0] for v in V['-slow']], 2))
    put('fastBack', span2([v[0] for v in V['-fast']], 2))
    for t, k in (('flatBack', '+flat'), ('tallBack', '+tall')):
        if k in V:
            e = sorted((v[1] for v in V[k]), key=abs)
            put(t, per1(e[0]) + ' to ' + per1(e[-1]))
    if '+low' in V:
        put('omMiss', '%.1f\\%%' % (100 * max(abs(v[1] - v[3]) for k in ('+low', '+high') for v in V[k])))
    t = read('ap_checks.txt')
    q = re.findall(
        r'all eight, stretch: moves by (\S+) ± (\S+), the error of the result itself is ([\d.]+)', t
    )
    assert len(q) == 2  # a map with a smaller, and one with a larger matter density
    for w, x in zip(('Low', 'High'), q):
        put('om%sMoves' % w, '$%+.1f\\%%\\pm%.1f\\%%$' % (100 * float(x[0]), 100 * float(x[1])))
    put('omAllowed', '%.2f\\%%' % (50 * float(q[0][2])))
    x = re.search(r'all eight, north against east: (\S+) ± ([\d.]+)', t)
    put('eastWest', '$%.1f\\%%\\pm%.1f\\%%$' % (-100 * float(x[1]), 100 * float(x[2])))
    put('eastWestSigma', math('%.1f\\sigma' % abs(float(x[1]) / float(x[2]))))
    x = re.search(r'all eight, one diagonal against the other: (\S+) ± ([\d.]+)', t)
    put('diagonals', '$%+.1f\\%%\\pm%.1f\\%%$' % (100 * float(x[1]), 100 * float(x[2])))
    d = [
        (n, float(e), float(v))
        for n, e, v in re.findall(r'(?m)^(\S+)\s+north against east\s+± (\S+) the real survey (\S+)', t)
    ]
    assert len(d) == 8
    for k, use in (
        ('Far', ('BOSS2', 'LRG2', 'LRG+ELG')),
        ('Near', ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'LRG1')),
    ):
        w = np.array([[e**-2, v] for n, e, v in d if n in use])
        assert len(w) == len(use)
        put(
            'eastWest' + k,
            '$%.1f\\%%\\pm%.1f\\%%$'
            % (-100 * (w[:, 0] * w[:, 1]).sum() / w[:, 0].sum(), 100 * w[:, 0].sum() ** -0.5),
        )  # as if the samples were independent
    C = [
        [float(y) for y in re.search(r'main: growth (\S+) ± \S+, stretch (\S+)% ±', l).groups()]
        for l in read('cosmology_choices.txt').split('\n')
        if ' main: growth' in l and not l.startswith('main')
    ]
    put('choicesGrowth', span2([c[0] for c in C], 2))
    put('choicesStretch', '$%+.1f\\%%$ to $%+.1f\\%%$' % (min(c[1] for c in C), max(c[1] for c in C)))
    k = [l for l in read('cosmology_choices.txt').split('\n') if l.startswith('motions known')][0]
    put(
        'speedsKnown',
        '$%+.1f\\%%\\pm%.1f\\%%$'
        % tuple(float(x) for x in re.search(r'main: .*?stretch (\S+)% ± (\S+)%', k).groups()),
    )
    S = {}
    for side in ('north', 'south'):
        for l in read('growth_%s.txt' % side).split('\n'):
            q = re.match(r'(\S+)\s+z = \S+ main\s+b (\S+) ± (\S+), e (\S+) ± ([\d.]+)', l)
            if q:
                S.setdefault(q.group(1), {})[side] = [float(x) for x in q.groups()[1:]]
    T = {
        m: [(s['north'][j] - s['south'][j]) / np.hypot(s['north'][j + 1], s['south'][j + 1]) for j in (0, 2)]
        for m, s in S.items()
        if len(s) == 2
    }
    put('sidesGrowth', math('%.1f\\sigma' % max(abs(v[0]) for v in T.values())))
    put('sidesStretch', math('%.1f\\sigma' % max(abs(v[1]) for v in T.values())))


def lensing_checks():
    """the other versions of the lensing and temperature maps, and what flat maps give: cross.py versions, and cross.py real with LMIN=50, with MAP=smica and with FLAT=64"""
    if not os.path.exists(PRINTED + '/cross_versions.txt'):
        return
    t = read('cross_versions.txt')
    far = []
    for v, name in (
        ('act-curl', 'Curl'),
        ('act-diff_f150_f090', 'Colors'),
        ('act-cibdeproj-less', 'Dust'),
        ('act-polonly-less', 'ActPolar'),
        ('act-tonly-less', 'ActTemp'),
        ('planck-PP-less', 'PlanckPolar'),
        ('planck-TT-less', 'PlanckTemp'),
    ):
        q = re.search(r'%s\s+all (\S+) ± (\S+) \((\S+) sigma' % re.escape(v), t)
        put('v' + name, '$%+.2f\\pm%.2f$' % (float(q[1]), float(q[2])))
        far.append(abs(float(q[3])))
    put('vWorst', math('%.1f\\sigma' % max(far)))
    t = read('test_errors.txt')
    [
        put(
            name,
            math(pm(*(float(x) for x in re.search(r'%s, all .*?ratio (\S+) ± (\S+)' % what, t).groups()))),
        )
        for name, what in (('ourLensScatter', 'lensing'), ('ourCoolScatter', 'cooling'))
    ]
    for name, f, d in (
        ('aFifty', 'cross_kappa_l50', 2),
        ('aFlat', 'cross_kappa_flat', 2),
        ('iSmica', 'cross_isw_smica', 1),
        ('iFlat', 'cross_isw_flat', 1),
    ):
        q = re.search(r'(?m)^all\s+A = (\S+) ± (\S+)', read(f + '.txt'))
        put(name, math(pm(float(q[1]), float(q[2]), d)))


def testset():
    """the outcome of the test set (docs/test-set.md), from what was printed on that day: others.py judge, nseries.py judge, truth.py fresh in the usual and in the flat maps, cross.py fresh"""
    if not os.path.exists(PRINTED + '/testset_judge.txt'):
        return
    t = read('testset_judge.txt') + read('testset_ns.txt')
    f = lambda x: float(x.replace('−', '-'))
    q = re.search(
        r'RULE 1: the sum of the (\d+) squares is (\d+), in \d+ sets drawn from the errors (\d+) \(middle\), (\S+) of them have more',
        t,
    )
    put('tSquares', q[1])
    put('tSum', q[2])
    put('tMiddle', q[3])
    put('tMore', per(f(q[4])))
    say = {
        'growth': lambda x, s: '$%+.3f\\pm%.3f$' % (x, s),
        'stretch': lambda x, s: '$%+.1f\\%%\\pm%.1f\\%%$' % (100 * x, 100 * s),
    }
    for k, w in say.items():
        q = re.search(r'RULE 2, %s: .*?mean (\S+) ± (\S+) \((\S+) sigma\)' % k, t)
        put(
            'tMean' + k.capitalize(),
            (
                w(f(q[1]), f(q[2]))
                if k == 'growth'
                else '$%+.2f\\%%\\pm%.2f\\%%$' % (100 * f(q[1]), 100 * f(q[2]))
            ),
        )
        put('tMean%sSigma' % k.capitalize(), math('%.1f\\sigma' % abs(f(q[3]))))
        put('tSpread' + k.capitalize(), re.search(r'RULE 3, %s: .*?ratio ([\d.]+)' % k, t)[1])
        q = re.search(r'RULE 6, %s: found (\S+), true (\S+), miss (\S+) ± ([\d.]+)' % k, t)
        put('tTheirs' + k.capitalize(), w(f(q[3]), f(q[4])))
    for k, d in (('growth', 3), ('stretch', 1)):  # what the third rule added to the errors: others.py raise
        q = re.search(
            r'%s: rms miss of the average (\S+), the errors say (\S+), so all samples get one more error of ([\d.]+), .*? go together by (\S+), the errors said (\S+), and'
            % k,
            read('testset_raise.txt'),
        )
        w = lambda x: '%.1f\\%%' % (100 * x)
        put('tRms' + k.capitalize(), w(f(q[1])))
        put('tSaid' + k.capitalize(), w(f(q[2])))
        put('tAdded' + k.capitalize(), w(f(q[3])))
        put('tTogether' + k.capitalize(), q[4])
        put('tTogetherSaid' + k.capitalize(), q[5])
    n = m = 0
    worst = []
    for a in ('rule4', 'rule4_flat'):
        t = read('testset_%s.txt' % a)
        q = re.search(r'RULE 4: (\d+) of (\d+) passed', t)
        n += int(q[1])
        m += int(q[2])
        worst += [
            (f(x), f(y))
            for x, y in re.findall(r'RULE 4: .*?all together (\S+) \(.*?the worst tenth (\S+) \(', t)
        ]
    put('tChancePassed', '%d' % n)
    put('tChanceTests', '%d' % m)
    put('tChanceWorst', '%.0f' % (100 * max(y for _, y in worst)))
    put('tChanceUsual', '%.0f' % (100 * np.median([y for _, y in worst])))
    q = re.search(r'noisy, all samples: (\S+) ± (\S+)', read('testset_rule5.txt'))
    put('tLens', math(pm(f(q[1]), f(q[2]))))


def table(name, head, rows, foot):
    open(TABLES + '/%s.tex' % name, 'w').write(
        head + '\\startdata\n' + ' \\\\\n'.join(rows) + '\n\\enddata\n' + foot
    )


if __name__ == '__main__':
    folder, statistics, cosmo, PRINTED, out = sys.argv[1:6]
    TABLES = out + '/tables'
    os.makedirs(TABLES, exist_ok=True)
    lists(folder, statistics)
    printed()
    cosmology(cosmo)
    scattering(cosmo)
    checks()
    lensing_checks()
    testset()
    open(out + '/numbers.tex', 'w').write(
        '% Written by finder/paper_numbers.py. Text and numbers that are typed by hand are in texts.tex\n'
        + ''.join('\\newcommand{\\%s}{%s}\n' % q for q in sorted(OUT.items()))
    )
    print('%d numbers' % len(OUT))
