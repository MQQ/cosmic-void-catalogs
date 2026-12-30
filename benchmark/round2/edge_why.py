"""Why does our finder keep more of its voids in a survey than REVOLVER's grid route? edge_why.py <universes...>, after edge.py.
REVOLVER drops every void whose basin touches a masked cell, and every void whose central cell holds few randoms. Ours drops a void
only if its centre lies on the edge. This script puts back the voids that REVOLVER dropped, lets our finder estimate its own
smoothing length as REVOLVER does, and compares equal numbers."""

import sys
import re
from edge import *
from voidlayer import Survey

S0 = 3.6e-4 ** (-1 / 3)
Ls = np.array([L] * 3)
tot = {}


def score(c, F, RF, m, top=None):
    """share of the voids F (without edges) that the list c has within 15 Mpc/h: all, and with a 30 Mpc/h sphere at least 95% inside; share of c that is right"""
    if top:
        k = np.argsort(-RF)[:top]
        F = F[k]
    q = cover(F, m, 30) > 0.95
    h = near(F, c, 15)
    return h.mean(), h[q].mean(), near(c, F, 15).mean() if not top else np.nan, len(c), len(F)


for u in sys.argv[1:]:
    x0, _ = lib.galaxies(UNI + '%s_g1.f32' % u, 2, 0.0)
    for case, kind, dil in (
        ('plain edges', 'full', False),
        ('DR1-like footprint', 'patchy', False),
        ('DR1-like footprint and completeness', 'patchy', True),
    ):
        m = footprint(kind)
        d = f'{W}rev_{u}_{case[:3]}{int(dil)}{kind}/'
        log = open(d + 'run.log').read()
        r = {}
        nb = int(re.search(r'Final bin size.*nbins = (\d+)', log)[1])
        h = float(re.search(r'Final bin size \[Mpc/h\]: ([\d.]+)', log)[1])
        s = float(re.search(r'Smoothing scale \[Mpc/h\]: ([\d.]+)', log)[1])
        box = float(re.search(r'Box size \[Mpc/h\]: ([\d.]+)', log)[1])
        h = box / nb
        raw = np.loadtxt(d + 'rawVoxelInfo/h.txt', skiprows=2)
        a = np.loadtxt(d + 'voxel-Voids_cat.txt')
        vx = raw[:, 2].astype(int)
        c = np.c_[vx // nb**2, vx // nb % nb, vx % nb] * h
        row = {int(q): i for i, q in enumerate(raw[:, 0])}
        i = np.array([row[int(q)] for q in a[:, 0]])
        off = xyz(a[:, 1], a[:, 2], a[:, 3]) - c[i]
        assert off.std(0).max() < 0.5, off.std(0)
        c = c + np.median(off, 0)
        ins = (comp(c, m) > 0) & (raw[:, 3] < 1)
        edge = raw[:, 1] == 1

        def ref(sig, cell, **k):
            g, _ = lib.gridws(x0, Ls, sig=sig, cell=cell, **k)
            return g

        g = ref(1.0, 0.310175, node=True)
        F, i = copies(g['vox'])
        RF = g['R'][i]
        q = comp(F, m) > 0
        F, RF = F[q], RF[q]
        g = ref(s / S0, h / S0, node=True)
        G, i = copies(g['vox'])
        RG = g['R'][i]
        q = comp(G, m) > 0
        G, RG = G[q], RG[q]
        now = xyz(a[:, 1], a[:, 2], a[:, 3])
        r['REVOLVER, as it is'] = score(now, F, RF, m)
        r['REVOLVER, as it is, against its own length'] = score(now, G, RG, m)
        r['REVOLVER, all voids inside'] = score(c[ins], F, RF, m)
        r['REVOLVER, all voids inside, own length'] = score(c[ins], G, RG, m)
        r['REVOLVER, only voids dropped at the edge'] = score(c[ins & edge], F, RF, m)
        x, y = mock(u, 'g1', m, dil)
        g = ref(1.0, 0.5, full=True)
        H, i = copies(g['par'])
        RH = g['Rc'][i]
        q = comp(H, m) > 0
        H, RH = H[q], RH[q]
        v1 = Survey(x, y, smooth=S0).find()
        sv = Survey(x, y)
        v2 = sv.find()
        r['ours, given the true length (edge.py)'] = score(v1['pos'], H, RH, m)
        r['ours, estimating its own length'] = score(v2['pos'], H, RH, m)
        n = len(H) // 2
        r['the N largest: REVOLVER, as it is'] = score(now, F, RF, m, n)
        r['the N largest: REVOLVER, all voids inside'] = score(c[ins], F, RF, m, n)
        r['the N largest: ours, own length'] = score(v2['pos'], H, RH, m, n)
        print(
            '%s %-36s smoothing: REVOLVER %.2f, ours %.2f, true spacing %.2f Mpc/h | REVOLVER drops %.2f of the voids inside the survey for touching the edge and %.2f for too few randoms'
            % (u, case, s, sv.smooth, S0, edge[ins].mean(), 1 - len(now) / (ins & ~edge).sum()),
            flush=True,
        )
        for k in r:
            tot.setdefault((case, k), []).append(r[k])
print(
    'N = half the number of our voids without edges. Well inside: at least 95% of a 30 Mpc/h sphere lies in the survey'
)
for (case, k), q in tot.items():
    q = np.mean(q, 0)
    print(
        '%-36s %-44s kept %.2f, well inside %.2f | right %s | %5d voids, %5d without edges'
        % (case, k, q[0], q[1], '  - ' if np.isnan(q[2]) else '%.2f' % q[2], q[3], q[4])
    )
