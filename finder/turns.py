"""Programs that run at once and take turns, for what the machine or a server can only bear a few times at once."""

import os
import time
import fcntl
import contextlib


@contextlib.contextmanager
def turn(name, n):
    """wait for one of n places"""
    os.makedirs('/tmp/turns', exist_ok=True)
    fs = [open('/tmp/turns/%s%d' % (name, i), 'w') for i in range(n)]
    while True:
        for f in fs:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue
            try:
                yield
            finally:
                [q.close() for q in fs]
            return
        time.sleep(2)
