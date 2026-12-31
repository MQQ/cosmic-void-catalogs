"""Two sets of columns had wrong names until version 1.1 of the catalogs: n15, w15 and e15 hold a sphere of 16 Mpc/h, n45, w45 and e45 one of 44. This gives them their right names, in all lists below a folder, and the finished lists their new version.
Only cards in the headers are written over, by others of the same length. The data stay as they are, byte for byte.

    python rename.py <folder> [so many files at once]"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

BLOCK, CARD = 2880, 80


def headers(f):
    """where each header of the file begins, and its cards"""
    at = 0
    end = f.seek(0, 2)
    while at < end:
        f.seek(at)
        h = b''
        while not re.search(rb'(?:^|(?<=[\x20-\x7e]))END {77}', h[-BLOCK:]) or len(h) == 0:
            b = f.read(BLOCK)
            if len(b) < BLOCK:
                raise ValueError('no end of a header in ' + f.name)
            h += b
        C = [h[i : i + CARD] for i in range(0, len(h), CARD)]
        C = C[: next(i for i, c in enumerate(C) if c.startswith(b'END' + b' ' * 77)) + 1]
        q = {c[:8].strip().decode(): c[10:].split(b'/')[0].strip() for c in C if c[8:10] == b'= '}
        n = int(q.get('NAXIS', 0))
        size = 1 if n else 0
        for i in range(1, n + 1):
            size *= int(q['NAXIS%d' % i])
        size = (
            abs(int(q['BITPIX'])) // 8 * int(q.get('GCOUNT', 1)) * (int(q.get('PCOUNT', 0)) + size)
            if n
            else 0
        )
        yield at, C
        at += len(h) + (size + BLOCK - 1) // BLOCK * BLOCK


def right(c):
    """the card as it should be"""
    if c.startswith(b'TTYPE'):
        return re.sub(
            rb"'([nwe])(15|45)( *)'",
            lambda m: b"'" + m[1] + {b'15': b'16', b'45': b'44'}[m[2]] + m[3] + b"'",
            c,
            count=1,
        )
    if c.startswith(b'TCOMM'):
        return re.sub(
            rb'(within )(15|45)( Mpc/h)',
            lambda m: m[1] + {b'15': b'16', b'45': b'44'}[m[2]] + m[3],
            c,
            count=1,
        )
    if c.startswith(b'VERSION ='):
        return c.replace(b"'1.1 ", b"'1.2 ", 1)
    return c


def one(path):
    n = 0
    size = os.path.getsize(path)
    with open(path, 'r+b') as f:
        for at, C in list(headers(f)):
            for i, c in enumerate(C):
                r = right(c)
                assert len(r) == CARD
                if r != c:
                    f.seek(at + i * CARD)
                    assert f.read(CARD) == c
                    f.seek(at + i * CARD)
                    f.write(r)
                    n += 1
    assert os.path.getsize(path) == size
    return n


if __name__ == '__main__':
    F = [
        os.path.join(d, x)
        for d, _, X in os.walk(sys.argv[1], followlinks=len(sys.argv) > 3)
        for x in X
        if x.endswith('.fits') and os.path.isfile(os.path.join(d, x))
    ]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as ex:
        N = list(ex.map(one, F, chunksize=64))
    print(
        '%s: %d lists, %d of them changed, %d cards in all'
        % (sys.argv[1], len(F), sum(n > 0 for n in N), sum(N))
    )
