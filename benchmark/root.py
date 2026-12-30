"""Where things are. Every script here starts with `from root import *`, so it can be run from any folder."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(HERE)  # simulations, res/ and w/ (scratch) are kept next to the scripts
for _d in ('res', 'w'):
    os.makedirs(os.path.join(HERE, _d), exist_ok=True)
sys.path[:0] = [HERE, ROOT + '/prototype']
