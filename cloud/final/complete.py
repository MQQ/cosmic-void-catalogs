# Are all lists there? For each set of simulated surveys: the files that most of its surveys have, and the surveys that lack one
import collections
import glob
import os
import sys

for home in sys.argv[1:]:
    for d in sorted(
        glob.glob(home + '/mocks/*') + glob.glob(home + '/map-*/mocks/*') + glob.glob(home + '/om*/mocks/*')
    ):
        S = {}
        for x in sorted(glob.glob(d + '/*')):
            if os.path.isdir(x):
                S[os.path.basename(x)] = frozenset(
                    f
                    for f in os.listdir(x)
                    if f.endswith(('_large.npz', '_small.npz', '_large.fits', '_small.fits'))
                    and not f.startswith('SDSS_SGC_large')
                    and os.path.getsize(x + '/' + f) > 0
                )
        if not S:
            print('%-40s empty' % d)
            continue
        n = collections.Counter(S.values())
        full = max(S.values(), key=len)
        bad = [k for k, v in S.items() if v != full]
        print(
            '%-44s %5d surveys, %3d files each, %d lack some%s'
            % (
                d.replace(home, ''),
                len(S),
                len(full),
                len(bad),
                ': ' + ' '.join('%s(%d)' % (k, len(S[k])) for k in bad[:6]) if bad else '',
            )
        )
