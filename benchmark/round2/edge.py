"""How well does each finder's own edge treatment work? edge.py <universe>
Truth for each finder = the voids it finds in the same galaxies without any survey edge."""

import sys
from survey import *
import pickle


def near(A, B, d):
    return (
        np.isfinite(cKDTree(B).query(A, distance_upper_bound=d)[0])
        if len(A) and len(B)
        else np.zeros(len(A), bool)
    )


if __name__ == '__main__':
    u = sys.argv[1]
    out = {}
    Ls = np.array([L] * 3)
    x0, _ = lib.galaxies(UNI + '%s_g1.f32' % u, 2, 0.0)
    ref = {}
    g, _ = lib.gridws(x0, Ls, node=True)
    ref['grid'] = (g['vox'], g['R'])
    g, _ = lib.gridws(x0, Ls, cell=0.5, full=True)
    ref['layer'] = (g['par'], g['Rc'])
    v = lib.vide(x0, Ls)
    ref['vide'] = (v['macro'], v['R'])
    ref['zobov'] = (v['circ'], v['R'])
    for k in ref:
        c, i = copies(ref[k][0])
        ref[k] = (c, ref[k][1][i])
    for case, kind, dil in (
        ('plain edges', 'full', False),
        ('DR1-like footprint', 'patchy', False),
        ('DR1-like footprint and completeness', 'patchy', True),
    ):
        m = footprint(kind)
        x, y = mock(u, 'g1', m, dil)
        tag = f'{u}_{case[:3]}{int(dil)}{kind}'
        res = {}

        def go(nm, f):
            t = time.time()
            try:
                res[nm] = f()
                res[nm]['sec'] = time.time() - t
            except Exception as e:
                print('   ', nm, 'FAILED', repr(e)[-700:], flush=True)

        go('layer', lambda: run_layer(x, y))
        go('grid', lambda: run_revolver(x, y, m, tag))
        go('vide', lambda: run_vide(x, m, tag, comp(x, m) if dil else None))
        go('zobov', lambda: run_revolver(x, y, m, tag + 'z', True))
        print(f'{u} {case}: {len(x)} galaxies', flush=True)
        out[case] = {}
        L_ = {}
        if 'layer' in res:
            v = res['layer']
            L_['our layer, all'] = ('layer', v['pos'], v['r_core'])
            k = v['coverage'] > 0.8
            L_['our layer, >80% inside'] = ('layer', v['pos'][k], v['r_core'][k])
        if 'grid' in res:
            v = res['grid']
            L_['REVOLVER grid'] = ('grid', v['pos'], v['R'])
        if 'vide' in res:
            v = res['vide']
            L_['VIDE 2.0, all'] = ('vide', v['pos'], v['R'])
            L_['VIDE 2.0, clean'] = ('vide', v['pos'][v['clean']], v['R'][v['clean']])
            L_['VIDE 2.0, central'] = ('vide', v['pos'][v['central']], v['R'][v['central']])
        if 'zobov' in res:
            v = res['zobov']
            L_['REVOLVER ZOBOV'] = ('zobov', v['pos'], v['R'])
        for nm, (k, c, R) in L_.items():
            F, RF = ref[k]
            ins = comp(F, m) > 0
            F1, R1 = F[ins], RF[ins]
            o = np.argsort(-R)[: max(1, len(R) // 3)]
            oF = np.argsort(-R1)[: len(R1) // 3]
            cv = cover(c, m)
            cF = cover(F1, m)
            r = dict(
                n=len(c),
                nref=len(F1),
                pure8=near(c, F, 8).mean(),
                pure15=near(c, F, 15).mean(),
                bigpure15=near(c[o], F, 15).mean(),
                rec8=near(F1, c, 8).mean(),
                rec15=near(F1, c, 15).mean(),
                bigrec15=near(F1[oF], c, 15).mean(),
                out=(comp(c, m) == 0).mean(),
                sec=res[k]['sec'],
                deep=near(F1[cF > 0.95], c, 15).mean() if (cF > 0.95).any() else np.nan,
            )
            out[case][nm] = r
            print(
                '   %-24s usable %5d of %5d in the full box | right within 15: %.2f, largest third %.2f | found again: %.2f, largest third %.2f, away from edges %.2f | outside survey %.2f | %.0f s'
                % (
                    nm,
                    r['n'],
                    r['nref'],
                    r['pure15'],
                    r['bigpure15'],
                    r['rec15'],
                    r['bigrec15'],
                    r['deep'],
                    r['out'],
                    r['sec'],
                ),
                flush=True,
            )
    pickle.dump(out, open(W + f'edge_{u}.pkl', 'wb'))
