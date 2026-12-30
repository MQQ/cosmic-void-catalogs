"""The hidden universes of the test set (docs/test-set.md). A program knows them, and nobody else does until our final method has read them.

    python sealed.py draw /data           once: draws 12 of the simulations c130 to c181, and for each of them a recipe for its galaxies, with a random number that it does not show. Prints only the checksum of the file
    python recipes.py tune u03 /data      then as for any other of our surveys (recipes.py): the galaxies must cluster as strongly as the real ones do. Shows nothing about the universe or the recipe
    python recipes.py make u03 0 /data    what four observers in it see
    python sealed.py open /data           the truth. Only when the readings of all of them are committed

The recipes lie between the ends of r01 to r14: each of the seven numbers that are changed there is drawn at random between its lowest and its highest value there, the same share of the way for all kinds of galaxies.
"""

import os
import sys
import json
import hashlib

FILE = os.environ.get('SEALED', '/data/sealed') + '/truth.json'
UNIVERSES = range(130, 182)
MANY = 12


def truth():
    return json.load(open(FILE))


def draw():
    import secrets

    if os.path.exists(FILE):
        sys.exit('there is a draw already')
    r = secrets.SystemRandom()
    os.makedirs(os.path.dirname(FILE), mode=0o700, exist_ok=True)
    c = r.sample(list(UNIVERSES), MANY)
    T = {
        'u%02d' % (i + 1): dict(universe=c[i], recipe=[r.uniform(-1, 1) for _ in range(7)])
        for i in range(MANY)
    } | {'salt': secrets.token_hex(16)}
    with open(os.open(FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f:
        json.dump(T, f, indent=1)
    [os.makedirs(os.path.dirname(FILE) + '/' + u, exist_ok=True) for u in T if u[0] == 'u']
    check()


def check():
    print('sha256 of the truth:', hashlib.sha256(open(FILE, 'rb').read()).hexdigest())


def mixed(q, shares, changed):
    """the recipe q, changed in all seven ways at once: by these shares of the steps to r01, r03, ... (below 0) or to r02, r04, ... (above 0)"""
    for t, j in zip(shares, range(1, 15, 2)):
        n, y = changed(q, j if t < 0 else j + 1)
        q = q | {n: q[n] + abs(t) * (y - q[n])}
    return q


def recipe(u, key, q, changed):
    """the recipe of a hidden universe for one kind of galaxies. q: that of r00"""
    q = mixed(q, truth()[u]['recipe'], changed)
    f = FILE.replace('truth', 'numbers')
    return q | (json.load(open(f)) if os.path.exists(f) else {}).get('%s %s %s' % (u, *key), {})


if __name__ == '__main__':
    if sys.argv[1] == 'draw':
        draw()
    if sys.argv[1] == 'check':
        check()
    if sys.argv[1] == 'open':
        check()
        T = truth()
        for u in sorted(k for k in T if k[0] == 'u'):
            print(
                u,
                'is c%03d' % T[u]['universe'],
                '| the recipe, from -1 (as r01, r03, ...) to 1 (as r02, r04, ...):',
                ' '.join('%+.2f' % t for t in T[u]['recipe']),
            )
