"""One survey or one mock, from the small files to the void lists, all finders. What is already there is not made again, so an interrupted run can simply start over.

python job.py real 0 <work> /data            the real surveys       ->  /data/catalogs
python job.py ez 17 <work> /data [novide]    one mock               ->  /data/mocks/ez/0017
(sets: abacus, ez, patchy, noise, thin, cut, c000 to c004 of universes.py, r00 to r14 and w100 of recipes.py, and VARIANTS of mocks.py such as abacus-slow; <work> should be fast: a disk in memory. ONLY=BGS,LRG1 in the environment: only these samples)
"""

import os
import sys
import time
import shutil
import traceback
import contextlib
import numpy as np
import catalog
import mocks
import surveys
import stats
from turns import turn
from astropy.table import Table

DESI = ('BGS', 'LRG1', 'LRG2', 'LRG+ELG')
SETS = (
    {
        'real': ('SDSS', 'BGS20', 'BGS', 'BOSS1', 'BOSS2', 'LRG1', 'LRG2', 'LRG+ELG'),
        'patchy': ('BOSS1', 'BOSS2'),
        'thin': ('BOSS1', 'BOSS2'),
        'cut': ('BOSS1', 'BOSS2'),
        'abacus': ('SDSS', 'BGS20') + DESI,
        'whole': ('BGS20',) + DESI,
    }
    | {'c%03d' % c: ('BGS20', 'BOSS1', 'BOSS2') * (c == 0) + ('LRG1', 'LRG2') for c in range(5)}
    | {'c000s': ('BGS20',), 'r00-early': ('BOSS1', 'BOSS2')}
)
BIG = int(os.environ.get('BIG', 16))  # so many of the largest samples at once


def samples(which):
    """the samples of a set of surveys. Those in other universes (w, u) don't show SDSS"""
    b = which.partition('-')[0]
    own = b[0] in 'rwud' and b[1:].isdigit()
    return SETS.get(which) or SETS.get(
        b, SETS['real'][1:] if own and b[0] != 'r' else SETS['real'] if own or b == 'noise' else DESI
    )


def main(which, i, work, folder, vide=True):
    t0 = time.time()
    src = surveys.source(folder)
    made = ''
    out = surveys.home(folder) + ('/catalogs' if which == 'real' else '/mocks/%s/%04d' % (which, i))
    os.makedirs(out, exist_ok=True)
    names = samples(which)
    say = lambda *a: print('%s %d %5.0f s' % (which, i, time.time() - t0), *a, flush=True)
    kinds = ('large', 'small', 'vide') if vide else ('large', 'small')
    names = [n for n in names if n in os.environ.get('ONLY', n).split(',')]
    todo = [
        (n, c, k)
        for n in names
        for c in surveys.CAPS
        for k in kinds
        if not os.path.exists(out + '/%s_%s_%s.npz' % (n, c, k))
    ]
    if which != 'real' and todo:
        src = made = work + '/%s%04d_%d' % (which, i, os.getpid())
        shutil.rmtree(src, ignore_errors=True)
        mocks.small(which, i, src, folder, {k for n in names for k in surveys.SLICES[n][0]})
    say('ready,', len(todo), 'lists to make')
    bad = 0
    for n in names:
        kk = [(c, k) for m, c, k in todo if m == n]
        if not kk:
            continue
        s = catalog.spacing(n, src)
        for c in surveys.CAPS:
            k1 = [k for d, k in kk if d == c]
            if not k1:
                continue
            p = surveys.load(n, c, src)
            for k in k1:
                f = out + '/%s_%s_%s' % (n, c, k)
                try:
                    if k == 'vide':
                        v = catalog.vide(p, work + '/vide_%s%04d_%s_%s' % (which, i, n, c), s)
                    else:
                        with turn('big', BIG) if n == 'LRG+ELG' and c == 'NGC' else contextlib.nullcontext():
                            v = catalog.ours(p, s if k == 'large' else 0.6 * s, s)
                    t = catalog.table(p, v, s)
                    t.write(f + '.fits', overwrite=True)
                    np.savez(f + '.tmp.npz', **stats.stack(p, t))
                    os.rename(f + '.tmp.npz', f + '.npz')
                    say(n, c, k, len(t), 'voids,', int(t['clear'].sum()), 'clear')
                except Exception as e:
                    if n == 'SDSS' and c == 'SGC':
                        say(n, c, k, 'none', repr(e)[:80])
                        continue  # too thin for a single void
                    bad += 1
                    say(n, c, k, 'FAILED', repr(e))
                    traceback.print_exc()
            del p
    if made:
        shutil.rmtree(made, ignore_errors=True)
    say('done' if not bad else '%d failed' % bad)
    return bad


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], 'novide' not in sys.argv) > 0)
