"""Where things are. Set VOIDS_ROUND3 to put the files somewhere else."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
WORK = os.environ.get('VOIDS_ROUND3', os.path.join(ROOT, 'data', 'round3')) + '/'
DESI, UNI = WORK + 'desi/', WORK + 'u/'
sys.path[:0] = [HERE, os.path.join(ROOT, 'benchmark', 'round2'), os.path.join(ROOT, 'prototype')]
